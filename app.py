
import os
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

# --- CONFIGURAÇÕES FÍSICAS (Gêmeo Digital) ---
DENSIDADE_AR = 1.225  # kg/m^3
CALOR_ESPECIFICO_AR = 1005  # J/(kg·K)
PERDA_JANELA = 15.0  # W/grau
PERDA_PORTA = 25.0   # W/grau

# --- FUNÇÕES AUXILIARES (Lógica Pura) ---

def _simular_fisica_passo(temp_atual, potencia_watts, dados_ambiente, dt):
    """Calcula a nova temperatura baseada no balanço de energia (Modelo PT1)."""
    vol = float(dados_ambiente.get('volume_m3', 50.0))
    n_janelas = int(dados_ambiente.get('num_janela', 0))
    n_portas = int(dados_ambiente.get('num_portas', 0))
    t_ext = float(dados_ambiente.get('temperatura_externa', 25.0))
    
    # Fator de perda estrutural (Substituindo a "perda_parede")
    fator_perda = float(dados_ambiente.get('fator_perda_estrutural', 0.5)) 
    
    # K_perda total
    k_perda_total = (vol * fator_perda) + (n_janelas * PERDA_JANELA) + (n_portas * PERDA_PORTA)
    
    # Balanço de Energia
    perda_watts = k_perda_total * (temp_atual - t_ext)
    potencia_liquida = potencia_watts - perda_watts
    
    # Capacidade Térmica da massa de ar (mc)
    capacidade_termica = (vol * DENSIDADE_AR) * CALOR_ESPECIFICO_AR
    
    # EDO Discretizada
    delta_t = (potencia_liquida * dt) / capacidade_termica
    
    return temp_atual + delta_t

def _calcular_pid_passo(erro_atual, dados_pid, limites_potencia, dt):
    """Núcleo do PID Digital com Anti-Windup (Travamento/Clamping)."""
    kp = float(dados_pid['kp'])
    ki = float(dados_pid['ki'])
    kd = float(dados_pid['kd'])
    integral_ant = float(dados_pid['integral_ant'])
    erro_ant = float(dados_pid['erro_ant'])
    min_pot, max_pot = limites_potencia

    # 1. Termos P e D
    P = kp * erro_atual
    
    # Evita divisão por zero no termo D
    if dt > 0:
        D = kd * ((erro_atual - erro_ant) / dt)
    else:
        D = 0.0

    # 2. Termo I (Tentativa)
    novo_integral_tentativa = integral_ant + (erro_atual * dt)
    I_tentativa = ki * novo_integral_tentativa

    # 3. Cálculo da Saída Bruta
    saida_bruta = P + I_tentativa + D

    # 4. Lógica de Travamento (Clamping)
    novo_integral_real = novo_integral_tentativa 
    saida_final = saida_bruta

    if saida_bruta > max_pot:
        saida_final = max_pot
        if erro_atual > 0: # Se erro tenta piorar a saturação
            novo_integral_real = integral_ant # Trava
            
    elif saida_bruta < min_pot:
        saida_final = min_pot
        if erro_atual < 0: # Se erro tenta piorar a saturação
            novo_integral_real = integral_ant # Trava

    return saida_final, novo_integral_real

# --- ENDPOINTS ---

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "online", "mensagem": "API de Controle PID rodando!"})

@app.route('/calibrar_ambiente', methods=['POST'])
def calibrar():
    d = request.json
    
    pot_max = float(d.get('potencia_aquecimento_watts', 2000.0))
    degrau_watts = pot_max * 0.5 # 50% da potência
    t_inicial = float(d.get('temperatura_atual', 20.0))
    
    historico_temp = [t_inicial]
    historico_tempo = [0]
    temp_sim = t_inicial
    dt = 1.0
    
    # Simulação Loop Aberto (até estabilizar)
    for i in range(1, 7200):
        temp_sim = _simular_fisica_passo(temp_sim, degrau_watts, d, dt)
        historico_temp.append(temp_sim)
        historico_tempo.append(i)
        
        if i > 200 and abs(historico_temp[-1] - historico_temp[-100]) < 0.05:
            break
    
    # Análise FOPDT
    delta_y = historico_temp[-1] - t_inicial
    if delta_y < 0.1: return jsonify({'error': 'Sistema não respondeu'}), 400

    K_processo = delta_y / degrau_watts 

    # Método dois pontos (63.2% e 28.3%)
    y_63 = t_inicial + 0.632 * delta_y
    y_28 = t_inicial + 0.283 * delta_y
    
    # Busca simples (primeiro índice que supera o valor)
    try:
        t_63 = next(t for t, y in zip(historico_tempo, historico_temp) if y >= y_63)
        t_28 = next(t for t, y in zip(historico_tempo, historico_temp) if y >= y_28)
    except StopIteration:
        return jsonify({'error': 'Erro na identificação da curva'}), 500

    tau = 1.5 * (t_63 - t_28) 
    theta = t_63 - tau        
    if theta < 0.1: theta = 0.5 

    # Ziegler-Nichols
    Kp_zn = (1.2 * tau) / (K_processo * theta)
    Ti_zn = 2.0 * theta
    Td_zn = 0.5 * theta

    return jsonify({
        'id': d.get('id'),
        'kp': Kp_zn, 
        'ki': Kp_zn / Ti_zn, 
        'kd': Kp_zn * Td_zn,
        'analise': {'K': K_processo, 'tau': tau, 'theta': theta}
    })

@app.route('/atualizar_estado_ambiente', methods=['POST'])
def atualizar():
    d = request.json
    env = d['ambiente_v3']
    state = d['estado_controle_pid']
    dt = float(d.get('dt_segundos', 60.0))
    if dt <= 0: dt = 60.0

    setpoint = float(env['setpoint_desejado'])
    temp_atual = float(env['temperatura_atual'])
    erro = setpoint - temp_atual
    
    dados_pid = {
        'kp': env.get('kp', 0), 'ki': env.get('ki', 0), 'kd': env.get('kd', 0),
        'integral_ant': state.get('integral_error_acumulado', 0),
        'erro_ant': state.get('previous_error', 0)
    }
    
    limites = (-float(env['potencia_refrigeracao_watts']), float(env['potencia_aquecimento_watts']))

    # Roda Lógica
    watts_saida, nova_integral = _calcular_pid_passo(erro, dados_pid, limites, dt)
    nova_temp = _simular_fisica_passo(temp_atual, watts_saida, env, dt)
    
    # Porcentagem para log
    percent = 0.0
    if watts_saida >= 0:
        percent = (watts_saida / limites[1]) * 100
    else:
        percent = (watts_saida / abs(limites[0])) * 100

    return jsonify({
        'id': env.get('id'),
        'nova_temperatura': nova_temp,
        'novo_integral_error_acumulado': nova_integral,
        'novo_previous_error': erro,
        'potencia_aplicada_percent': percent
    })

@app.route('/prever_tempo', methods=['POST'])
def prever():
    d = request.json
    env = d['ambiente_v3'].copy()
    state = d['estado_controle_pid'].copy()
    novo_setpoint = float(d.get('novo_setpoint'))
    
    env['setpoint_desejado'] = novo_setpoint
    
    # Estado temporário da simulação
    temp_sim = float(env['temperatura_atual'])
    integral_sim = float(state.get('integral_error_acumulado', 0))
    erro_ant_sim = float(state.get('previous_error', 0))
    
    pot_aq = float(env['potencia_aquecimento_watts'])
    pot_ref = float(env['potencia_refrigeracao_watts'])
    limites = (-pot_ref, pot_aq)
    dt = 60.0
    
    for minuto in range(1, 721): # Até 12 horas
        erro = novo_setpoint - temp_sim
        
        if abs(erro) < 0.1:
            return jsonify({'id': env.get('id'), 'tempo_estimado_minutos': minuto})

        dados_pid = {
            'kp': env.get('kp', 0), 'ki': env.get('ki', 0), 'kd': env.get('kd', 0),
            'integral_ant': integral_sim, 'erro_ant': erro_ant_sim
        }
        
        watts, nova_int = _calcular_pid_passo(erro, dados_pid, limites, dt)
        temp_sim = _simular_fisica_passo(temp_sim, watts, env, dt)
        
        integral_sim = nova_int
        erro_ant_sim = erro
            
    return jsonify({'id': env.get('id'), 'tempo_estimado_minutos': -1})

if __name__ == '__main__':
    # Pega a porta do ambiente (obrigatório para Render) ou usa 5000 local
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)