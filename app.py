from datetime import datetime
import os
import re
import textwrap
from zoneinfo import ZoneInfo

import librosa
import librosa.display
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import requests
from scipy.signal import butter, hilbert, sosfiltfilt, welch
import streamlit as st

# --- URL DO SEU WEBHOOK DO GOOGLE SHEETS PESSOAL ---
WEBHOOK_SHEETS_URL = "SUA_URL_DO_GOOGLE_APPS_SCRIPT_AQUI"

# Caminho opcional para o logotipo da VINCI no repositório GitHub
LOGO_VINCI_PATH = "vinci_logo.png"

# Fuso horário oficial de Manaus (UTC-4)
TZ_MANAUS = ZoneInfo("America/Manaus")

st.set_page_config(
    page_title="VINCI | Inspeção Preditiva Aeroportuária",
    page_icon="✈️",
    layout="centered",
)

# --- ESTILO VISUAL AEROPORTUÁRIO + TRAVA DE CAIXA ALTA NA DIGITAÇÃO ---
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #071324 0%, #0d213c 100%);
            color: #f1f5f9;
        }
        .aero-banner {
            background: linear-gradient(90deg, #0a1f3d 0%, #123566 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-left: 5px solid #38bdf8;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 18px;
        }
        .aero-tag {
            font-size: 11px;
            letter-spacing: 1.5px;
            text-transform: uppercase;
            color: #7dd3fc;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .aero-title {
            font-size: 22px;
            font-weight: 700;
            color: #ffffff;
            margin: 0;
        }
        .aero-sub {
            font-size: 13px;
            color: #cbd5e1;
            margin-top: 6px;
            margin-bottom: 0;
        }
        div[data-testid="stTextInput"] input {
            text-transform: uppercase !important;
            font-weight: 700;
            letter-spacing: 0.8px;
        }
        .stButton > button, .stDownloadButton > button {
            width: 100%;
            background-color: #0284c7;
            color: white;
            font-weight: 700;
            border-radius: 8px;
            border: none;
            padding: 0.65rem 1rem;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #0369a1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- MULTIPLICADORES DE FREQUÊNCIA DE FALHA POR MODELO (PADRÃO SKF, EM ORDENS DE fr) ---
MULTIPLICADORES_ROLAMENTOS = {
    "6304": {"BPFO": 2.57, "BPFI": 4.43, "BSF": 1.67},
    "6205": {"BPFO": 3.58, "BPFI": 5.42, "BSF": 2.36},
    "6306": {"BPFO": 3.07, "BPFI": 4.93, "BSF": 1.99},
    "6212": {"BPFO": 4.11, "BPFI": 5.89, "BSF": 2.79},
    "6312": {"BPFO": 3.05, "BPFI": 4.95, "BSF": 1.98},
    "6314": {"BPFO": 3.06, "BPFI": 4.94, "BSF": 1.99},
    "PADRAO": {"BPFO": 3.05, "BPFI": 4.95, "BSF": 1.99},
}

# --- 1. CADASTRO DE BOMBAS ---
CADASTRO_BOMBAS = {
    # Bombas de Água Gelada Secundária (BAGS): 6314-C3 | 2900 a 3100 RPM
    **{
        tag: {
            "tipo": "Bomba",
            "subtipo": "Água Gelada Secundária (BAGS)",
            "trecho_bhs": None,
            "rolamento_la": "6314-C3",
            "rolamento_lna": "6314-C3",
            "rpm_min": 2900,
            "rpm_max": 3100,
            "rpm_nominal": 3000,
            "aceita_lubrificacao": True,
            "lowcut": 2500,
            "highcut": 8000,
            "lp_env": 650,
        }
        for tag in [
            "MAOMBOM056",
            "MAOMBOM057",
            "MAOMBOM058",
            "MAOMBOM059",
            "MAOMBOM060",
            "MAOMBOM061",
        ]
    },
    # Bombas de Água Gelada Primária (BAGP): 6212-ZZ-C3 (LA) e 6312-ZZ-C3 (LNA) | 1650 a 1750 RPM
    **{
        tag: {
            "tipo": "Bomba",
            "subtipo": "Água Gelada Primária (BAGP)",
            "trecho_bhs": None,
            "rolamento_la": "6212-ZZ-C3",
            "rolamento_lna": "6312-ZZ-C3",
            "rpm_min": 1650,
            "rpm_max": 1750,
            "rpm_nominal": 1700,
            "aceita_lubrificacao": False,
            "lowcut": 2500,
            "highcut": 8000,
            "lp_env": 500,
        }
        for tag in [
            "MAOMBOM001",
            "MAOMBOM002",
            "MAOMBOM003",
            "MAOMBOM009",
            "MAOMBOM010",
            "MAOMBOM029",
            "MAOMBOM030",
            "MAOMBOM031",
        ]
    },
    # Bombas de Água Condensada (BAC): 6314-C3 | 1500 a 1650 RPM
    **{
        tag: {
            "tipo": "Bomba",
            "subtipo": "Água Condensada (BAC)",
            "trecho_bhs": None,
            "rolamento_la": "6314-C3",
            "rolamento_lna": "6314-C3",
            "rpm_min": 1500,
            "rpm_max": 1650,
            "rpm_nominal": 1575,
            "aceita_lubrificacao": True,
            "lowcut": 2500,
            "highcut": 8000,
            "lp_env": 500,
        }
        for tag in [
            "MAOMBOM004",
            "MAOMBOM005",
            "MAOMBOM006",
            "MAOMBOM007",
            "MAOMBOM008",
            "MAOMBOM015",
            "MAOMBOM016",
            "MAOMBOM017",
        ]
    },
}

# --- 2. CADASTRO DE MOTORREDUTORES DAS ESTEIRAS (BHS) ---
# Formato: TAG: (Trecho, BHS, Rolamento LA, Rolamento LNA) — todos blindados
DADOS_BHS_RAW = {
    # Azul (MCP1)
    "MAOESLP051": ("TL1.3", "Azul (MCP1)", "6306-2Z", "6205-2Z"),
    "MAOESLP052": ("TL1.4", "Azul (MCP1)", "6306-2Z", "6205-2Z"),
    "MAOESLP053": ("TL1.5", "Azul (MCP1)", "6306-2Z", "6205-2Z"),
    "MAOESLP054": ("TL1.6", "Azul (MCP1)", "6304-2Z", "6304-2Z"),
    "MAOESLP055": ("TL1.7", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP056": ("TL1.8", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP057": ("TL1.9", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP058": ("TL1.10", "Azul (MCP1)", "6304-2Z", "6304-2Z"),
    "MAOESLP059": ("TL1.11", "Azul (MCP1)", "6304-2Z", "6304-2Z"),
    "MAOESLP060": ("TL1.12", "Azul (MCP1)", "6304-2Z", "6304-2Z"),
    "MAOESLP061": ("TL1.13", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP062": ("TL1.14", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP063": ("TL1.15", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP064": ("TL1.16", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    "MAOESLP065": ("TL1.17", "Azul (MCP1)", "6304-2Z", "6304-2RS"),
    # Gol (MCP2)
    "MAOESLP001": ("TL2.1", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP002": ("TL2.2", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP004": ("TL2.4", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP005": ("TL2.5", "Gol (MCP2)", "6304-2Z", "6304-2Z"),
    "MAOESLP006": ("TL2.6", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP007": ("TL2.7", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    "MAOESLP008": ("TL2.8", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    "MAOESLP009": ("TL2.9", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    "MAOESLP012": ("TL2.12", "Gol (MCP2)", "6304-2Z", "6304-2Z"),
    "MAOESLP013": ("TL2.13", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP014": ("TL2.14", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP015": ("TL2.15", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    "MAOESLP016": ("TL2.16", "Gol (MCP2)", "6306-2Z", "6205-2Z"),
    "MAOESLP017": ("TL2.17", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    "MAOESLP018": ("TL2.18", "Gol (MCP2)", "6304-2Z", "6304-2RS"),
    # Internacional (MCP3)
    "MAOESLP037": ("TL3.1", "Internacional (MCP3)", "6306-2Z", "6205-2Z"),
    "MAOESLP038": ("TL3.2", "Internacional (MCP3)", "6306-2Z", "6205-2Z"),
    "MAOESLP039": ("TL3.3", "Internacional (MCP3)", "6304-2Z", "6304-2RS"),
    "MAOESLP040": ("TL3.4", "Internacional (MCP3)", "6304-2Z", "6304-2Z"),
    "MAOESLP041": ("TL3.5", "Internacional (MCP3)", "6304-2Z", "6304-2RS"),
    "MAOESLP042": ("TL3.6", "Internacional (MCP3)", "6304-2Z", "6304-2Z"),
    "MAOESLP043": ("TL3.7", "Internacional (MCP3)", "6304-2Z", "6304-2RS"),
    "MAOESLP044": ("TL3.8", "Internacional (MCP3)", "6304-2Z", "6304-2RS"),
    "MAOESLP045": ("TL3.9", "Internacional (MCP3)", "6304-2Z", "6304-2RS"),
    "MAOESLP046": ("TL3.10", "Internacional (MCP3)", "6304-2Z", "6304-2Z"),
    "MAOESLP047": ("TL3.11", "Internacional (MCP3)", "6304-2Z", "6304-2Z"),
    "MAOESLP048": ("TL3.12", "Internacional (MCP3)", "6304-2Z", "6304-2Z"),
    # Latam (MCP4)
    "MAOESLP019": ("TL4.1", "Latam (MCP4)", "6306-2Z", "6205-2Z"),
    "MAOESLP020": ("TL4.2", "Latam (MCP4)", "6304-2Z", "6304-2Z"),
    "MAOESLP021": ("TL4.3", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP022": ("TL4.4", "Latam (MCP4)", "6306-2Z", "6205-2Z"),
    "MAOESLP024": ("TL4.6", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP025": ("TL4.7", "Latam (MCP4)", "6304-2Z", "6304-2Z"),
    "MAOESLP026": ("TL4.8", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP027": ("TL4.9", "Latam (MCP4)", "6304-2Z", "6304-2Z"),
    "MAOESLP028": ("TL4.10", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP032": ("TL4.14", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP033": ("TL4.15", "Latam (MCP4)", "6306-2Z", "6205-2Z"),
    "MAOESLP034": ("TL4.16", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP035": ("TL4.17", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
    "MAOESLP036": ("TL4.18", "Latam (MCP4)", "6304-2Z", "6304-2RS"),
}

CADASTRO_MOTORREDUTORES = {
    tag: {
        "tipo": "Motorredutor",
        "subtipo": f"BHS {bhs}",
        "trecho_bhs": trecho_bhs,
        "rolamento_la": rol_la,
        "rolamento_lna": rol_lna,
        "rpm_min": 1500,
        "rpm_max": 1750,
        "rpm_nominal": 1750,
        "aceita_lubrificacao": False,
        "lowcut": 3000,
        "highcut": 9500,
        "lp_env": 500,
    }
    for tag, (trecho_bhs, bhs, rol_la, rol_lna) in DADOS_BHS_RAW.items()
}

CADASTRO_ATIVOS = {**CADASTRO_BOMBAS, **CADASTRO_MOTORREDUTORES}

CONFIG_PADRAO_OUTROS = {
    "Bomba": {
        "subtipo": "Não Especificado",
        "trecho_bhs": None,
        "rolamento_la": None,
        "rolamento_lna": None,
        "rpm_min": 1500,
        "rpm_max": 1750,
        "rpm_nominal": 1750,
        "aceita_lubrificacao": True,
        "lowcut": 2500,
        "highcut": 8000,
        "lp_env": 500,
    },
    "Motorredutor": {
        "subtipo": "Motorredutor (Não Cadastrado)",
        "trecho_bhs": None,
        "rolamento_la": None,
        "rolamento_lna": None,
        "rpm_min": 1500,
        "rpm_max": 1750,
        "rpm_nominal": 1750,
        "aceita_lubrificacao": False,
        "lowcut": 3000,
        "highcut": 9500,
        "lp_env": 500,
    },
}

NOMES_COMPONENTES = {
    "BPFO": "Pista Externa (BPFO)",
    "BPFI": "Pista Interna (BPFI)",
    "BSF": "Elementos Rolantes (BSF)",
}
CORES_FALHA = {"BPFO": "#dc2626", "BPFI": "#2563eb", "BSF": "#16a34a"}


def obter_agora_manaus():
    return datetime.now(TZ_MANAUS)


def carregar_logo_vinci():
    if os.path.exists(LOGO_VINCI_PATH):
        try:
            return Image.open(LOGO_VINCI_PATH).convert("RGBA")
        except Exception:
            return None
    return None


def extrair_metadados_audio(nome_arquivo):
    """Extrai TAG e ROL1/ROL2 do nome do arquivo de áudio.

    ROL1 -> LNA (Lado Não Acoplado)
    ROL2 -> LA (Lado Acoplado)
    """
    nome_upper = nome_arquivo.upper()

    match_tag = re.search(r"(MAO[A-Z]{3,5}\d{3})", nome_upper)
    tag_audio = match_tag.group(1) if match_tag else None

    match_rol = re.search(r"ROL[\s_-]*([12])\b", nome_upper)
    if not match_rol:
        match_rol = re.search(r"ROL([12])", nome_upper)

    if match_rol:
        num_rol = match_rol.group(1)
        if num_rol == "1":
            lado_coleta = "LNA"
            rol_tag = "ROL1"
        else:
            lado_coleta = "LA"
            rol_tag = "ROL2"
    else:
        lado_coleta = None
        rol_tag = None

    return tag_audio, lado_coleta, rol_tag


def formatar_os(os_texto):
    """Recebe 6 dígitos (sem pontuação) e retorna no formato '123.123'."""
    digitos = re.sub(r"\D", "", os_texto or "")
    if len(digitos) == 6:
        return f"{digitos[:3]}.{digitos[3:]}", True
    return digitos, False


def obter_perfil_ativo(trecho, tipo_selecionado):
    if trecho in CADASTRO_ATIVOS:
        perfil = dict(CADASTRO_ATIVOS[trecho])
        perfil["cadastrado"] = True
        return perfil
    perfil = dict(
        CONFIG_PADRAO_OUTROS.get(
            tipo_selecionado, CONFIG_PADRAO_OUTROS["Bomba"]
        )
    )
    perfil["tipo"] = tipo_selecionado
    perfil["cadastrado"] = False
    return perfil


def obter_multiplicadores_rolamento(modelo_rolamento):
    if not modelo_rolamento:
        return MULTIPLICADORES_ROLAMENTOS["PADRAO"], "Padrão Genérico"
    codigo_base = modelo_rolamento.upper().split("-")[0].strip()
    if codigo_base in MULTIPLICADORES_ROLAMENTOS:
        return MULTIPLICADORES_ROLAMENTOS[codigo_base], modelo_rolamento
    return MULTIPLICADORES_ROLAMENTOS["PADRAO"], f"{modelo_rolamento} (Padrão)"


def enviar_para_planilha(
    data_hora,
    os_formatada,
    tipo,
    subtipo,
    trecho,
    lado_coleta,
    rol_tag,
    rolamento_usado,
    rpm_faixa,
    nome_arquivo,
    status_geral,
):
    if "SUA_URL" in WEBHOOK_SHEETS_URL:
        return
    payload = {
        "data_hora": data_hora,
        "os": os_formatada,
        "trecho": trecho,
        "arquivo": nome_arquivo,
        "status": status_geral,
        "obs": (
            f"OS: {os_formatada} | Ativo: {tipo} ({subtipo}) | Mancal:"
            f" {lado_coleta} ({rol_tag}) | Rolamento: {rolamento_usado} |"
            f" {rpm_faixa} | Welch Mediana | Horário Manaus (AMT)"
        ),
    }
    try:
        requests.post(WEBHOOK_SHEETS_URL, json=payload, timeout=5)
    except Exception as e:
        print(f"Erro ao enviar para planilha: {e}")


def isolar_envelope_rolamento(y, sr, lowcut, highcut, lp_env):
    y = y - np.mean(y)
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    nyq = 0.5 * sr
    high_efetivo = min(highcut, nyq * 0.9)
    low_efetivo = min(lowcut, high_efetivo * 0.7)

    sos_band = butter(
        4, [low_efetivo / nyq, high_efetivo / nyq], btype="band", output="sos"
    )
    sinal_isolado = sosfiltfilt(sos_band, y)

    envelope = np.abs(hilbert(sinal_isolado))

    if lp_env < nyq:
        sos_lp = butter(4, lp_env / nyq, btype="low", output="sos")
        envelope = sosfiltfilt(sos_lp, envelope)

    return sinal_isolado, envelope, low_efetivo, high_efetivo


def calcular_espectro_welch_mediana(envelope, sr):
    env_centered = envelope - np.mean(envelope)
    nperseg = min(len(env_centered), int(sr * 2.0))
    nperseg = max(256, nperseg)
    noverlap = nperseg // 2

    freqs, pxx = welch(
        env_centered,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        average="median",
    )
    mag = np.sqrt(np.maximum(pxx, 0.0))
    return freqs, mag


def analisar_espectro_envoltoria(
    fft_freqs, fft_mag, rpm_min, rpm_max, multiplicadores
):
    fr_min = rpm_min / 60.0
    fr_max = rpm_max / 60.0
    resultados = {}

    for codigo in ["BPFO", "BPFI", "BSF"]:
        mult = multiplicadores[codigo]
        f_low = mult * fr_min
        f_high = mult * fr_max

        mask_1x = (fft_freqs >= f_low) & (fft_freqs <= f_high)
        margem = max(12.0, (f_high - f_low) * 1.5)
        mask_viz = (
            (fft_freqs >= max(5.0, f_low - margem))
            & (fft_freqs <= f_high + margem)
            & (~mask_1x)
        )

        ruido_fundo = (
            float(np.median(fft_mag[mask_viz]))
            if np.any(mask_viz)
            else float(
                np.median(fft_mag[(fft_freqs >= 10) & (fft_freqs <= 600)])
            )
        )
        ruido_fundo = max(ruido_fundo, 1e-9)

        if np.any(mask_1x):
            freqs_1x = fft_freqs[mask_1x]
            mags_1x = fft_mag[mask_1x]
            idx_max_1x = int(np.argmax(mags_1x))
            pico_1x = float(mags_1x[idx_max_1x])
            freq_pico_1x = float(freqs_1x[idx_max_1x])
            snr_1x = pico_1x / ruido_fundo
        else:
            pico_1x, freq_pico_1x, snr_1x = 0.0, (f_low + f_high) / 2.0, 0.0

        f2_low, f2_high = f_low * 2.0, f_high * 2.0
        mask_2x = (fft_freqs >= f2_low) & (fft_freqs <= f2_high)
        mask_viz_2x = (
            (fft_freqs >= max(5.0, f2_low - margem))
            & (fft_freqs <= f2_high + margem)
            & (~mask_2x)
        )
        ruido_2x = (
            float(np.median(fft_mag[mask_viz_2x]))
            if np.any(mask_viz_2x)
            else ruido_fundo
        )
        ruido_2x = max(ruido_2x, 1e-9)

        if np.any(mask_2x):
            freqs_2x = fft_freqs[mask_2x]
            mags_2x = fft_mag[mask_2x]
            idx_max_2x = int(np.argmax(mags_2x))
            pico_2x = float(mags_2x[idx_max_2x])
            freq_pico_2x = float(freqs_2x[idx_max_2x])
            snr_2x = pico_2x / ruido_2x
        else:
            pico_2x, freq_pico_2x, snr_2x = 0.0, (f2_low + f2_high) / 2.0, 0.0

        snr_max = max(snr_1x, snr_2x)
        harmonico_dominante = "1x" if snr_1x >= snr_2x else "2x"
        freq_dominante = freq_pico_1x if snr_1x >= snr_2x else freq_pico_2x
        pico_dominante = pico_1x if snr_1x >= snr_2x else pico_2x

        if snr_max >= 2.5:
            suspeita_falha = True
            badge = "ATENÇÃO / SUSPEITA"
            resumo_tecnico = (
                f"Pico destacado em {freq_dominante:.1f} Hz"
                f" ({harmonico_dominante}), atingindo {snr_max:.1f}x o ruído"
                " de fundo. Pode indicar estágio inicial de falha na pista ou"
                " interferência de fonte externa. Exige nova auscultação para"
                " confirmação."
            )
        else:
            suspeita_falha = False
            badge = "ÍNTEGRA"
            resumo_tecnico = (
                f"Sem picos relevantes acima do ruído de fundo (máx."
                f" {snr_max:.1f}x em {freq_dominante:.1f} Hz). Comportamento"
                " espectral compatível com pista íntegra."
            )

        resultados[codigo] = {
            "mult": mult,
            "f_low": f_low,
            "f_high": f_high,
            "snr_max": snr_max,
            "freq_dominante": freq_dominante,
            "pico_dominante": pico_dominante,
            "suspeita_falha": suspeita_falha,
            "badge": badge,
            "resumo_tecnico": resumo_tecnico,
        }

    return resultados


def aplicar_cabecalho_graficos(
    fig,
    logo_img,
    data_assinatura,
    tipo,
    subtipo,
    trecho,
    os_formatada,
    lado_coleta,
    rol_tag,
    rolamento_label,
    rpm_faixa_str,
    nome_arquivo,
):
    """Desenha barra institucional, título à esquerda e logo isolada à direita (sem sobreposição)."""
    fonte = "DejaVu Sans"
    cor_navy = "#0a1f3d"
    cor_azul = "#0284c7"

    header_ax = fig.add_axes([0.0, 0.945, 1.0, 0.055])
    header_ax.set_facecolor(cor_navy)
    header_ax.set_xticks([])
    header_ax.set_yticks([])
    for spine in header_ax.spines.values():
        spine.set_visible(False)

    header_ax.text(
        0.04,
        0.5,
        "VINCI AIRPORTS  |  INSPEÇÃO PREDITIVA AEROPORTUÁRIA — MANAUS (AMT)",
        color="#f8fafc",
        fontsize=8.8,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )
    header_ax.text(
        0.96,
        0.5,
        f"Emissão: {data_assinatura}",
        color="#7dd3fc",
        fontsize=8.0,
        va="center",
        ha="right",
        family=fonte,
    )

    fig.text(
        0.05,
        0.928,
        f"ANÁLISE ISOLADA DE ROLAMENTO — {tipo.upper()}",
        color=cor_navy,
        fontsize=11.0,
        fontweight="bold",
        va="top",
        ha="left",
        family=fonte,
    )
    fig.text(
        0.05,
        0.906,
        f"{subtipo}  |  TAG: {trecho}  |  OS: {os_formatada}",
        color=cor_azul,
        fontsize=8.8,
        fontweight="bold",
        va="top",
        ha="left",
        family=fonte,
    )
    fig.text(
        0.05,
        0.888,
        f"Mancal: {lado_coleta} ({rol_tag} - {rolamento_label})  |  Rotação:"
        f" {rpm_faixa_str}",
        color="#334155",
        fontsize=8.0,
        va="top",
        ha="left",
        family=fonte,
    )
    fig.text(
        0.05,
        0.872,
        f"Arquivo: {nome_arquivo}",
        color="#64748b",
        fontsize=7.4,
        style="italic",
        va="top",
        ha="left",
        family=fonte,
    )

    if logo_img is not None:
        logo_ax = fig.add_axes([0.80, 0.870, 0.15, 0.062])
        logo_ax.axis("off")
        logo_ax.imshow(logo_img)

    fig.add_artist(
        Line2D(
            [0.05, 0.95],
            [0.856, 0.856],
            transform=fig.transFigure,
            color=cor_azul,
            linewidth=1.4,
        )
    )


def gerar_pagina_laudo(
    trecho,
    os_formatada,
    perfil,
    lado_coleta,
    rol_tag,
    rolamento_analisado,
    nome_arquivo,
    data_assinatura,
    rpm_faixa_str,
    low_ef,
    high_ef,
    fator_crista,
    analise_pistas,
    pistas_com_alerta,
    baixa_lubrificacao,
    logo_img,
):
    """Gera a Página 2 (Laudo Técnico) em formato A4 centralizado e profissional."""
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    tipo = perfil["tipo"]
    subtipo = perfil["subtipo"]
    aceita_lub = perfil["aceita_lubrificacao"]
    trecho_bhs = perfil.get("trecho_bhs")
    rol_la = perfil.get("rolamento_la")
    rol_lna = perfil.get("rolamento_lna")

    fonte = "DejaVu Sans"
    cor_navy = "#0a1f3d"
    cor_azul = "#0284c7"
    cor_texto = "#1e293b"
    cor_subtexto = "#475569"
    cor_borda = "#cbd5e1"
    cor_fundo_card = "#f8fafc"

    # --- 1. BARRA SUPERIOR INSTITUCIONAL ---
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.945),
            1.0,
            0.055,
            boxstyle="square,pad=0",
            facecolor=cor_navy,
            edgecolor="none",
        )
    )
    ax.text(
        0.04,
        0.973,
        "VINCI AIRPORTS  |  INSPEÇÃO PREDITIVA AEROPORTUÁRIA — MANAUS (AMT)",
        color="#f8fafc",
        fontsize=8.8,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )
    ax.text(
        0.96,
        0.973,
        f"Emissão: {data_assinatura}",
        color="#7dd3fc",
        fontsize=8.0,
        va="center",
        ha="right",
        family=fonte,
    )

    # --- 2. TÍTULO CENTRALIZADO E LOGO ---
    if logo_img is not None:
        logo_ax = fig.add_axes([0.81, 0.875, 0.13, 0.055])
        logo_ax.axis("off")
        logo_ax.imshow(logo_img)

    ax.text(
        0.50,
        0.908,
        "LAUDO TÉCNICO DE INSPEÇÃO PREDITIVA",
        color=cor_navy,
        fontsize=14.0,
        fontweight="bold",
        va="center",
        ha="center",
        family=fonte,
    )
    ax.text(
        0.50,
        0.885,
        "Análise Acústica de Rolamentos por Envoltória — Aeroporto de Manaus"
        " (MAO)",
        color=cor_subtexto,
        fontsize=8.6,
        va="center",
        ha="center",
        family=fonte,
    )
    ax.plot([0.06, 0.94], [0.868, 0.868], color=cor_azul, linewidth=1.6)

    # --- 3. SEÇÃO 1: IDENTIFICAÇÃO DO ATIVO ---
    ax.text(
        0.06,
        0.848,
        "1. IDENTIFICAÇÃO DO ATIVO E PARÂMETROS DE COLETA",
        color=cor_navy,
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.715),
            0.88,
            0.122,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            facecolor=cor_fundo_card,
            edgecolor=cor_borda,
            linewidth=0.9,
        )
    )

    equip_label = f"{tipo} — {subtipo}"
    if trecho_bhs:
        equip_label = f"{tipo} — {subtipo} ({trecho_bhs})"

    col_esq = [
        ("Tag / OS:", f"{trecho}   (OS: {os_formatada})"),
        ("Equipamento:", equip_label),
        (
            "Mancal / Rolamento:",
            f"{lado_coleta} ({rol_tag}) — {rolamento_analisado}",
        ),
        (
            "Aceita Lubrificação:",
            "Sim" if aceita_lub else "Não (Rolamento Blindado)",
        ),
    ]
    col_dir = [
        ("Faixa de Rotação:", rpm_faixa_str),
        ("Banda Isolada:", f"{low_ef:.0f} Hz a {high_ef:.0f} Hz"),
        ("Método Espectral:", "Welch (Mediana)"),
        ("Fator de Crista:", f"{fator_crista:.2f}"),
    ]

    y_pos = 0.822
    for (lbl_e, val_e), (lbl_d, val_d) in zip(col_esq, col_dir):
        ax.text(
            0.08,
            y_pos,
            lbl_e,
            color=cor_subtexto,
            fontsize=8.1,
            fontweight="bold",
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.255,
            y_pos,
            val_e,
            color=cor_texto,
            fontsize=8.1,
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.57,
            y_pos,
            lbl_d,
            color=cor_subtexto,
            fontsize=8.1,
            fontweight="bold",
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.735,
            y_pos,
            val_d,
            color=cor_texto,
            fontsize=8.1,
            va="center",
            ha="left",
            family=fonte,
        )
        y_pos -= 0.022

    info_extra = f"Arquivo analisado: {nome_arquivo}"
    if rol_la and rol_lna:
        info_extra = (
            f"Cadastro do Ativo: LA (ROL2) = {rol_la}  |  LNA (ROL1) ="
            f" {rol_lna}   •   Arquivo: {nome_arquivo}"
        )

    ax.text(
        0.08,
        0.725,
        info_extra,
        color=cor_subtexto,
        fontsize=7.4,
        style="italic",
        va="center",
        ha="left",
        family=fonte,
    )

    # --- 4. SEÇÃO 2: INTEGRIDADE DAS PISTAS (BPFO, BPFI, BSF) ---
    ax.text(
        0.06,
        0.688,
        "2. AVALIAÇÃO ESPECTRAL POR COMPONENTE (INTEGRIDADE DAS PISTAS
