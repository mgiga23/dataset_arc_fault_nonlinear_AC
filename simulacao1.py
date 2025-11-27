#========================================================================================
# Aplicação de Autoencoders para Detecção de Arcos Elétricos em Instalações Residenciais Conforme a NBR IEC 62606
# Autor: Gil Gabriel Muanido, 2025
# Special Topic: Artifical Intelligence
# Programa de Pós-Graduação em Engenharia Elétrica
# Universidade Federal de Santa Maria (UFSM)
# Email: gil.muanido@acad.ufsm.br
# Professor: Rodrigo Varela Tambara
# Programa de Pós-Graduação em Engenharia Elétrica
# Universidade Federal de Santa Maria (UFSM)
# =====================================================================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import pandas as pd
import os
from tqdm import tqdm
from scipy.integrate import solve_ivp

# ==================================================================================
# CONFIGURAÇÕES INICIAIS - PARÂMETROS DA REDE BRASILEIRA
# ==================================================================================
VOLTAGE_RMS = 220.0              # Tensão RMS (Brasil)
FREQUENCY = 60.0                 # Frequência (Brasil)
SAMPLING_RATE = 100000           # 100 kHz conforme artigo
SIMULATION_TIME = 0.1            # 100 ms de simulação (conforme artigo)
TIME_STEP = 1 / SAMPLING_RATE
TIME = np.arange(0, SIMULATION_TIME, TIME_STEP)

# ==================================================================================
# FUNÇÕES AUXILIARES
# ==================================================================================
def generate_sine_wave(t, amplitude=None, frequency=FREQUENCY, phase=0):
    """Gera onda senoidal da rede elétrica"""
    if amplitude is None:
        amplitude = VOLTAGE_RMS * np.sqrt(2)  # Valor de pico
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)

def apply_filter(signal, cutoff_freq, filter_order=4, filter_type='low'):
    """Aplica filtro Butterworth para suavização realista"""
    nyquist = 0.5 * SAMPLING_RATE
    normal_cutoff = cutoff_freq / nyquist
    b, a = butter(filter_order, normal_cutoff, btype=filter_type)
    return filtfilt(b, a, signal)

def calculate_thd(current_signal):
    """Calcula Taxa de Distorção Harmônica (THD)"""
    from scipy.fft import fft, fftfreq
    
    # Calcular FFT
    N = len(current_signal)
    yf = fft(current_signal)
    xf = fftfreq(N, TIME_STEP)[:N//2]
    
    # Magnitudes
    magnitudes = 2.0/N * np.abs(yf[0:N//2])
    
    # Encontrar componente fundamental
    fundamental_idx = np.argmin(np.abs(xf - FREQUENCY))
    fundamental_mag = magnitudes[fundamental_idx] if fundamental_idx < len(magnitudes) else 1e-6
    
    # Calcular THD (harmônicos 2-40)
    harmonic_indices = []
    harmonic_amps = []
    
    for h in range(2, 41):
        harmonic_freq = h * FREQUENCY
        idx = np.argmin(np.abs(xf - harmonic_freq))
        if idx < len(magnitudes) and xf[idx] < 3000:  # Limitar até 3kHz
            harmonic_indices.append(idx)
            harmonic_amps.append(magnitudes[idx])
    
    thd = np.sqrt(sum(amp**2 for amp in harmonic_amps)) / fundamental_mag if fundamental_mag > 0 else 0
    return thd * 100  # Em porcentagem

# ==================================================================================
# MODELAGEM DE CARGAS NÃO LINEARES
# ==================================================================================
def generate_phone_charger_load(t, voltage, base_power=10):
    """
    Simula carregador de celular (retificador monofásico com capacitor)
    Conforme literatura: Zhang2025LowVoltageAC, Lezama2024SimulationEF
    """
    # Parâmetros realistas para carregador
    capacitance = 470e-6          # 470μF - capacitor típico
    diode_forward_voltage = 0.7   # Queda de tensão do diodo
    esr = 0.1                     # Resistência série equivalente do capacitor
    
    voltage_peak = VOLTAGE_RMS * np.sqrt(2)
    current = np.zeros_like(t)
    
    # Simular retificador de onda completa com capacitor
    for i, time_point in enumerate(t):
        theta = 2 * np.pi * FREQUENCY * time_point
        v_instant = voltage_peak * np.sin(theta)
        
        # Lógica do retificador: conduz quando tensão > tensão do capacitor + queda do diodo
        if np.abs(v_instant) > diode_forward_voltage:
            # Corrente de pico durante carregamento do capacitor
            if v_instant > 0:
                charging_current = (v_instant - diode_forward_voltage) / (esr + 1e-3)
            else:
                charging_current = (v_instant + diode_forward_voltage) / (esr + 1e-3)
            
            # Limitar corrente máxima realista
            max_current = 2.0  # 2A máximo típico para carregadores
            current[i] = np.clip(charging_current, -max_current, max_current)
        else:
            current[i] = 0
    
    # Adicionar harmônicos característicos de carregadores
    harmonic_amplitudes = [0.3, 0.15, 0.08, 0.05]  # 3º, 5º, 7º, 9º harmônicos
    for h, amp in enumerate(harmonic_amplitudes, start=1):
        harmonic_order = 2*h + 1  # Harmônicos ímpares
        current += amp * np.max(np.abs(current)) * np.sin(2 * np.pi * harmonic_order * FREQUENCY * t + np.random.uniform(0, 2*np.pi))
    
    # Adicionar ruído de comutação de alta frequência (50-150 kHz)
    switching_freq = np.random.uniform(80e3, 120e3)
    switching_noise = 0.05 * np.max(np.abs(current)) * np.sin(2 * np.pi * switching_freq * t + np.random.uniform(0, 2*np.pi))
    current += switching_noise
    
    # Normalizar para potência desejada
    rms_current = np.sqrt(np.mean(current**2))
    if rms_current > 0:
        scaling_factor = (base_power / VOLTAGE_RMS) / rms_current
        current *= scaling_factor
    
    # Filtrar para realismo (banda passante até 5kHz)
    current = apply_filter(current, 5000, filter_order=4)
    
    return current

def generate_led_dimmer_load(t, voltage, dimming_level=0.7, base_power=8):
    """
    Simula LED com dimer (controle de fase TRIAC)
    Conforme literatura: Ferracuti2025RealTimeSA, Kim2025PCBintegrableSF
    """
    # Calcular ângulo de disparo baseado no nível de dimmer
    # Curva não-linear realista para TRIAC
    firing_angle = np.pi * (1 - dimming_level**0.7)
    
    voltage_peak = VOLTAGE_RMS * np.sqrt(2)
    current = np.zeros_like(t)
    
    # Parâmetros realistas do driver LED
    led_forward_voltage = 2.8    # Tensão típica de LED
    triac_commutation_time = 5e-6  # Tempo de comutação do TRIAC
    
    for i, time_point in enumerate(t):
        theta = 2 * np.pi * FREQUENCY * time_point
        
        # Lógica do TRIAC: conduz após o ângulo de disparo até zero crossing
        cycle_position = theta % np.pi
        
        if cycle_position >= firing_angle:
            # Suavizar transição com tempo de comutação
            transition_factor = 1 / (1 + np.exp(-(cycle_position - firing_angle) / (triac_commutation_time * 2 * np.pi * FREQUENCY)))
            
            # Calcular corrente do LED
            v_instant = voltage_peak * np.sin(theta)
            if v_instant > led_forward_voltage:
                instantaneous_current = (v_instant - led_forward_voltage) / (VOLTAGE_RMS**2 / base_power)
                current[i] = transition_factor * instantaneous_current
        else:
            current[i] = 0
    
    # Adicionar harmônicos característicos de TRIAC
    triac_harmonics = [2, 3, 4, 5, 6, 7]  # Harmônicos pares e ímpares
    triac_amplitudes = [0.25, 0.45, 0.15, 0.08, 0.05, 0.03]
    
    for h, amp in zip(triac_harmonics, triac_amplitudes):
        current += amp * np.max(np.abs(current)) * np.sin(2 * np.pi * h * FREQUENCY * t + np.random.uniform(0, 2*np.pi))
    
    # Adicionar ripple do driver LED (100-150 kHz)
    driver_freq = np.random.uniform(100e3, 150e3)
    driver_ripple = 0.1 * np.max(np.abs(current)) * np.sin(2 * np.pi * driver_freq * t)
    current += driver_ripple
    
    # Normalizar potência
    rms_current = np.sqrt(np.mean(current**2))
    if rms_current > 0:
        scaling_factor = (base_power / VOLTAGE_RMS) / rms_current
        current *= scaling_factor
    
    # Filtrar para realismo
    current = apply_filter(current, 20000, filter_order=4)
    
    return current

def generate_computer_smps_load(t, voltage, base_power=65):
    """
    Simula fonte chaveada de computador (SMPS)
    Conforme literatura: Wang2025LightweightAA, Thakur2025ArcFD
    """
    voltage_peak = VOLTAGE_RMS * np.sqrt(2)
    current = np.zeros_like(t)
    
    # Parâmetros realistas de SMPS
    switching_freq = np.random.uniform(60e3, 100e3)  # Frequência de comutação
    has_pfc = np.random.random() > 0.3  # 70% dos computadores modernos têm PFC
    
    # Corrente pulsada do retificador + harmônicos
    for i, time_point in enumerate(t):
        theta = 2 * np.pi * FREQUENCY * time_point
        
        # Pico de corrente durante carregamento do capacitor de entrada
        if np.abs(np.sin(theta)) > 0.8:  # Condução nos picos da tensão
            peak_factor = 3.0 if has_pfc else 5.0  # Menor pico com PFC
            current[i] = peak_factor * (base_power / VOLTAGE_RMS) * np.exp(-abs(theta - np.pi/2) * 5)
        else:
            # Corrente mínima de carga
            current[i] = 0.1 * (base_power / VOLTAGE_RMS) * np.abs(np.sin(theta))
    
    # Adicionar ripple de comutação
    switching_ripple = 0.3 * np.max(np.abs(current)) * np.sin(2 * np.pi * switching_freq * t + np.random.uniform(0, 2*np.pi))
    current += switching_ripple
    
    # Adicionar harmônicos característicos
    harmonic_amplitudes = {
        2: 0.15,  # 2º harmônico
        3: 0.25,  # 3º harmônico
        4: 0.10,  # 4º harmônico  
        5: 0.08,  # 5º harmônico
        6: 0.05,  # 6º harmônico
        7: 0.03   # 7º harmônico
    }
    
    for h, amp in harmonic_amplitudes.items():
        current += amp * np.max(np.abs(current)) * np.sin(2 * np.pi * h * FREQUENCY * t + np.random.uniform(0, 2*np.pi))
    
    # Se tem PFC, corrente mais próxima da senoidal
    if has_pfc:
        fundamental_current = (base_power / VOLTAGE_RMS) * np.sin(2 * np.pi * FREQUENCY * t)
        current = 0.7 * fundamental_current + 0.3 * current
    
    # Normalizar potência média
    avg_power = VOLTAGE_RMS * np.sqrt(np.mean(current**2))
    if avg_power > 0:
        current *= (base_power / avg_power)
    
    # Filtrar para realismo
    current = apply_filter(current, 30000, filter_order=4)
    
    return current

def generate_pv_inverter_load(t, voltage, base_power=1000):
    """
    Simula inversor fotovoltaico residencial
    Conforme literatura: Prasad2023OptimalTH, Ferracuti2025RealTimeSA
    """
    # Parâmetros realistas de inversor
    power_factor = np.random.uniform(0.95, 0.99)  # Fator de potência típico
    thd_limit = 0.05  # Limite de THD conforme norma
    
    # Corrente fundamental com fator de potência controlado
    phase_shift = np.arccos(power_factor) * np.sign(np.random.uniform(-1, 1))
    fundamental_current = (base_power / (VOLTAGE_RMS * power_factor)) * np.sin(2 * np.pi * FREQUENCY * t + phase_shift)
    
    # Harmônicos de comutação controlados
    switching_freq = np.random.uniform(15e3, 25e3)  # Frequência de comutação típica
    
    # Harmônicos característicos de inversores
    switch_harmonics = []
    for k in range(1, 6):
        freq = switching_freq + k * FREQUENCY
        if freq < 50e3:  # Limite de banda relevante
            amp = (0.02 - k*0.003) * np.max(np.abs(fundamental_current))
            switch_harmonics.append((freq, amp))
    
    harmonic_current = np.zeros_like(t)
    for freq, amp in switch_harmonics:
        harmonic_current += amp * np.sin(2 * np.pi * freq * t + np.random.uniform(0, 2*np.pi))
    
    # Harmônicos de baixa frequência controlados (para manter THD < 5%)
    low_freq_harmonics = {}
    for h in range(2, 10):
        # Decaimento exponencial com a ordem do harmônico
        amp = thd_limit * np.max(np.abs(fundamental_current)) * (0.8**h)
        low_freq_harmonics[h] = amp
    
    for h, amp in low_freq_harmonics.items():
        harmonic_current += amp * np.sin(2 * np.pi * h * FREQUENCY * t + np.random.uniform(0, 2*np.pi))
    
    # Corrente total
    current = fundamental_current + harmonic_current
    
    # Filtrar para realismo (filtro de saída do inversor)
    current = apply_filter(current, 10000, filter_order=4)
    
    return current

def generate_residential_load_profile(t, voltage):
    """
    Gera um perfil de carga residencial combinando múltiplos dispositivos
    Conforme metodologia do artigo: Lezama2024SimulationEF, Wangwiwattana2024InDepthSO
    """
    # Definir dispositivos típicos em uma residência
    total_current = np.zeros_like(t)
    
    # 1. Iluminação LED (30% da carga)
    led_power = 15  # Watts totais para iluminação
    led_count = 3
    for _ in range(led_count):
        dimming = np.random.uniform(0.4, 1.0)  # Níveis variados de dimmer
        led_current = generate_led_dimmer_load(t, voltage, dimming_level=dimming, base_power=led_power/led_count)
        total_current += led_current
    
    # 2. Carregadores de dispositivos (20% da carga)
    charger_power = 10  # Watts totais
    charger_count = 2
    for _ in range(charger_count):
        charger_current = generate_phone_charger_load(t, voltage, base_power=charger_power/charger_count)
        total_current += charger_current
    
    # 3. Computador/notebook (25% da carga)
    computer_current = generate_computer_smps_load(t, voltage, base_power=65)
    total_current += computer_current
    
    # 4. Televisão (15% da carga)
    tv_current = generate_computer_smps_load(t, voltage, base_power=80)  # Similar a computador mas com harmônicos diferentes
    # Adicionar harmônicos específicos de TV
    tv_current += 0.15 * np.max(np.abs(tv_current)) * np.sin(2 * np.pi * 3 * FREQUENCY * t + np.random.uniform(0, 2*np.pi))
    total_current += tv_current
    
    # 5. Pequenos eletrodomésticos (10% da carga)
    small_appliance_current = generate_phone_charger_load(t, voltage, base_power=15)  # Similar a carregadores mas maior potência
    total_current += small_appliance_current
    
    # Filtrar para suavizar transições
    total_current = apply_filter(total_current, 5000, filter_order=4)
    
    return total_current

# ==================================================================================
# ADIÇÃO DE RUÍDO REALISTA E CALIBRAÇÃO
# ==================================================================================
def add_realistic_noise(current, noise_level=0.01):
    """Adiciona ruído de fundo realista à corrente"""
    # Ruído gaussiano de fundo
    gaussian_noise = noise_level * np.max(np.abs(current)) * np.random.normal(0, 1, len(current))
    
    # Ruído de linha (50/60 Hz e harmônicos)
    line_noise = noise_level * np.max(np.abs(current)) * (
        0.5 * np.sin(2 * np.pi * FREQUENCY * TIME + np.random.uniform(0, 2*np.pi)) +
        0.3 * np.sin(2 * np.pi * 2 * FREQUENCY * TIME + np.random.uniform(0, 2*np.pi)) +
        0.2 * np.sin(2 * np.pi * 3 * FREQUENCY * TIME + np.random.uniform(0, 2*np.pi))
    )
    
    # Ruído de radiofrequência ambiente (AM/FM)
    rf_noise = 0.5 * noise_level * np.max(np.abs(current)) * np.random.normal(0, 0.5, len(current))
    
    # Eventos de comutação realistas (chaves, relés)
    num_switching_events = int(2.5 * SIMULATION_TIME)  # 2.5 eventos por segundo
    for _ in range(num_switching_events):
        idx = np.random.randint(0, len(current))
        duration = np.random.randint(10, 100)  # 10-100 amostras (0.1-1ms)
        if idx + duration < len(current):
            spike_amplitude = np.random.uniform(0.1, 0.5) * np.max(np.abs(current))
            # Pico de corrente com decaimento exponencial
            decay = np.exp(-np.linspace(0, 5, duration))
            current[idx:idx+duration] += spike_amplitude * decay
    
    return current + gaussian_noise + line_noise + rf_noise

def calibrate_load_parameters(load_type):
    """Calibra parâmetros com base em especificações reais de equipamentos"""
    calibrations = {
        'phone_charger': {
            'power_range': (5, 20),
            'typical_thd': (80, 120),    # THD típico em porcentagem
            'harmonic_profile': [0.15, 0.30, 0.10, 0.08]  # H2-H5
        },
        'led_dimmer': {
            'power_range': (3, 15),
            'typical_thd': (60, 80),
            'dimming_range': (0.1, 1.0)
        },
        'computer': {
            'power_range': (30, 150),
            'pfc_present': True,
            'typical_power_factor': (0.95, 0.99),
            'typical_thd': (5, 15)
        },
        'pv_inverter': {
            'power_range': (500, 3000),
            'typical_power_factor': (0.95, 1.0),
            'typical_thd': (2, 5)
        },
        'residential_profile': {
            'power_range': (200, 1500),
            'typical_power_factor': (0.85, 0.95),
            'typical_thd': (15, 30)
        }
    }
    
    if load_type in calibrations:
        return calibrations[load_type]
    else:
        return calibrations['residential_profile']

# ==================================================================================
# GERAÇÃO DO DATASET SINTÉTICO
# ==================================================================================
def generate_synthetic_dataset(num_samples_per_class=500, output_dir='synthetic_data'):
    """
    Gera um dataset sintético completo de cargas residenciais
    Conforme metodologia do artigo e literaturas citadas
    """
    # Criar diretório de saída
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f'{output_dir}/normal', exist_ok=True)
    
    print("=== GERAÇÃO DE DATASET SINTÉTICO PARA DETECÇÃO DE ARCOS ELÉTRICOS ===")
    print(f"Parâmetros de simulação:")
    print(f"- Tensão: {VOLTAGE_RMS} V RMS")
    print(f"- Frequência: {FREQUENCY} Hz")
    print(f"- Taxa de amostragem: {SAMPLING_RATE/1000:.1f} kHz")
    print(f"- Tempo de simulação: {SIMULATION_TIME*1000:.1f} ms")
    print(f"- Número de amostras por classe: {num_samples_per_class}")
    
    metadata = []
    load_types = ['phone_charger', 'led_dimmer', 'computer', 'pv_inverter', 'residential_profile']
    
    for load_type in load_types:
        print(f"\nGerando amostras para: {load_type.replace('_', ' ').title()}")
        
        calibration = calibrate_load_parameters(load_type)
        power_range = calibration['power_range']
        
        for i in tqdm(range(num_samples_per_class)):
            # Gerar tensão da rede com pequena variação realista
            voltage_amplitude = VOLTAGE_RMS * np.sqrt(2) * np.random.uniform(0.98, 1.02)
            voltage_phase = np.random.uniform(-0.05, 0.05)  # Pequeno deslocamento de fase
            voltage = generate_sine_wave(TIME, amplitude=voltage_amplitude, phase=voltage_phase)
            
            # Parâmetros aleatórios dentro de faixas realistas
            base_power = np.random.uniform(power_range[0], power_range[1])
            
            # Gerar corrente com base no tipo de carga
            if load_type == 'phone_charger':
                dimming_level = None
                current = generate_phone_charger_load(TIME, voltage, base_power)
                load_description = f"Carregador celular {base_power:.1f}W"
            
            elif load_type == 'led_dimmer':
                dimming_level = np.random.uniform(calibration['dimming_range'][0], calibration['dimming_range'][1])
                current = generate_led_dimmer_load(TIME, voltage, dimming_level=dimming_level, base_power=base_power)
                load_description = f"LED com dimer ({dimming_level:.1f}) {base_power:.1f}W"
            
            elif load_type == 'computer':
                current = generate_computer_smps_load(TIME, voltage, base_power=base_power)
                load_description = f"Computador/notebook {base_power:.1f}W"
            
            elif load_type == 'pv_inverter':
                current = generate_pv_inverter_load(TIME, voltage, base_power=base_power)
                load_description = f"Inversor fotovoltaico {base_power:.1f}W"
            
            elif load_type == 'residential_profile':
                current = generate_residential_load_profile(TIME, voltage)
                # Ajustar potência total
                rms_current = np.sqrt(np.mean(current**2))
                if rms_current > 0:
                    scaling_factor = (base_power / VOLTAGE_RMS) / rms_current
                    current *= scaling_factor
                load_description = f"Perfil residencial agregado {base_power:.1f}W"
            
            # Adicionar ruído de fundo realista
            noise_level = np.random.uniform(0.005, 0.02)  # 0.5% a 2% de ruído
            current = add_realistic_noise(current, noise_level=noise_level)
            
            # Calcular métricas
            thd = calculate_thd(current)
            rms_current = np.sqrt(np.mean(current**2))
            apparent_power = VOLTAGE_RMS * rms_current
            active_power = np.mean(voltage * current)
            power_factor = active_power / apparent_power if apparent_power > 0 else 0
            
            # Criar dataframe e salvar
            df = pd.DataFrame({
                'time': TIME,
                'voltage': voltage,
                'current': current
            })
            
            filename = f"{output_dir}/normal/{load_type}_{i+1:04d}.csv"
            df.to_csv(filename, index=False)
            
            # Adicionar metadados
            metadata.append({
                'sample_id': f"{i+1:04d}",
                'load_type': load_type,
                'load_description': load_description,
                'base_power': base_power,
                'rms_current': rms_current,
                'apparent_power': apparent_power,
                'active_power': active_power,
                'power_factor': power_factor,
                'thd_percent': thd,
                'sampling_rate_hz': SAMPLING_RATE,
                'voltage_rms': VOLTAGE_RMS,
                'frequency_hz': FREQUENCY,
                'filename': filename
            })
    
    # Salvar metadados
    metadata_df = pd.DataFrame(metadata)
    metadata_file = f"{output_dir}/metadata.csv"
    metadata_df.to_csv(metadata_file, index=False)
    
    print(f"\n{'='*80}")
    print(f"DATASET GERADO COM SUCESSO!")
    print(f"{'='*80}")
    print(f"- Total de amostras: {len(metadata_df)}")
    print(f"- Classes: {', '.join(load_types)}")
    print(f"- Dados normais salvos em: {output_dir}/normal/")
    print(f"- Metadados salvos em: {metadata_file}")
    print(f"- Amostragem: {SAMPLING_RATE/1000:.1f} kHz")
    print(f"- THD médio por classe:")
    
    # Estatísticas por classe
    for load_type in load_types:
        class_data = metadata_df[metadata_df['load_type'] == load_type]
        if not class_data.empty:
            avg_thd = class_data['thd_percent'].mean()
            avg_power = class_data['active_power'].mean()
            print(f"  • {load_type.replace('_', ' ').title()}: THD={avg_thd:.1f}%, Potência={avg_power:.1f}W")
    
    return metadata_df

# ==================================================================================
# DEMONSTRAÇÃO E VISUALIZAÇÃO
# ==================================================================================
def demonstrate_load_generation():
    """Demonstra a geração de diferentes tipos de cargas com visualizações"""
    print("\n=== DEMONSTRAÇÃO DA GERAÇÃO DE CARGAS NÃO LINEARES ===")
    
    # Gerar tensão da rede
    voltage = generate_sine_wave(TIME)
    
    # Criar figura para comparação
    plt.figure(figsize=(15, 12))
    
    # Tipos de cargas para demonstração
    load_types = ['phone_charger', 'led_dimmer', 'computer', 'pv_inverter']
    titles = ['Carregador de Celular', 'LED com Dimer', 'Computador', 'Inversor Fotovoltaico']
    
    for i, (load_type, title) in enumerate(zip(load_types, titles), 1):
        if load_type == 'phone_charger':
            current = generate_phone_charger_load(TIME, voltage, base_power=10)
        elif load_type == 'led_dimmer':
            current = generate_led_dimmer_load(TIME, voltage, dimming_level=0.7, base_power=8)
        elif load_type == 'computer':
            current = generate_computer_smps_load(TIME, voltage, base_power=65)
        elif load_type == 'pv_inverter':
            current = generate_pv_inverter_load(TIME, voltage, base_power=1000)
        
        # Calcular THD
        thd = calculate_thd(current)
        
        # Plotar forma de onda
        plt.subplot(2, 2, i)
        plt.plot(TIME[:2000]*1000, current[:2000], 'b-', linewidth=1.5, label='Corrente')
        plt.plot(TIME[:2000]*1000, voltage[:2000]/np.max(np.abs(voltage[:2000]))*np.max(np.abs(current[:2000])), 
                 'r--', alpha=0.7, label='Tensão (normalizada)')
        plt.title(f'{title}\nTHD: {thd:.1f}%')
        plt.xlabel('Tempo (ms)')
        plt.ylabel('Amplitude (A)')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')
        plt.tight_layout()
    
    # Salvar figura
    plt.savefig('cargas_nao_lineares_comparacao.png', dpi=300, bbox_inches='tight')
    print("- Figura salva: cargas_nao_lineares_comparacao.png")
    
    # Plotar espectro de frequência para uma carga representativa
    plt.figure(figsize=(12, 6))
    
    # Escolher carregador de celular para análise espectral
    example_current = generate_phone_charger_load(TIME, voltage, base_power=10)
    
    from scipy.fft import fft, fftfreq
    
    # Calcular FFT
    N = len(example_current)
    yf = fft(example_current)
    xf = fftfreq(N, TIME_STEP)[:N//2]
    magnitudes = 2.0/N * np.abs(yf[0:N//2])
    
    plt.plot(xf, magnitudes, 'b-')
    plt.title('Espectro de Frequência - Carregador de Celular')
    plt.xlabel('Frequência (Hz)')
    plt.ylabel('Magnitude')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 2000)  # Mostrar até 2kHz
    
    # Marcar harmônicos importantes
    for h in range(1, 11):
        harmonic_freq = h * FREQUENCY
        plt.axvline(x=harmonic_freq, color='r', linestyle='--', alpha=0.3)
        plt.text(harmonic_freq+5, plt.ylim()[1]*0.9, f'{h}º', rotation=90, fontsize=8)
    
    plt.tight_layout()
    plt.savefig('espectro_carregador.png', dpi=300, bbox_inches='tight')
    print("- Figura salva: espectro_carregador.png")
    
    plt.show()

# ==================================================================================
# FUNÇÃO PRINCIPAL
# ==================================================================================
def main():
    """Função principal para execução do código"""
    # 1. Demonstrar geração de cargas
    demonstrate_load_generation()
    
    # 2. Gerar dataset completo (comentar se não quiser gerar o dataset completo)
    print("\n\nGerar dataset completo? (s/n)")
    response = input().strip().lower()
    
    if response == 's':
        metadata = generate_synthetic_dataset(num_samples_per_class=200)
        print("\nDataset gerado com sucesso!")
    else:
        print("\nDataset não gerado. Execute a função generate_synthetic_dataset() manualmente quando necessário.")
    
    print("\n=== EXECUÇÃO CONCLUÍDA ===")

if __name__ == "__main__":
    main()