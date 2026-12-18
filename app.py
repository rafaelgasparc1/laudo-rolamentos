import base64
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

# --- URL DO SEU WEBHOOK DO GOOGLE SHEETS / DRIVE ---
WEBHOOK_SHEETS_URL = "https://script.google.com/macros/s/AKfycbzif6IqPyGIsaZvfRd3EYvzRcq82rSSIOulHt3saXXq8GWbZ2Aw0ybgacCXruV6U92e/exec"

# Caminho opcional para o logotipo da VINCI no repositório GitHub
LOGO_VINCI_PATH = "vinci_logo.png"

# Fuso horário oficial de Manaus (UTC-4)
TZ_MANAUS = ZoneInfo("America/Manaus")

# Parâmetros da análise paralela de velocidade variável (BAGS)
BAGS_RPM_MIN_VALIDO = 800
BAGS_RPM_MAX_VALIDO = 3600
BAGS_TOLERANCIA_RPM = 50
BAGS_FALLBACK_RPM_MIN = 2500
BAGS_FALLBACK_RPM_MAX = 3000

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
    # Bombas de Água Gelada Secundária (BAGS): 6314-C3 | Velocidade variável (inversor)
    **{
        tag: {
            "tipo": "Bomba",
            "subtipo": "Água Gelada Secundária (BAGS)",
            "trecho_bhs": None,
            "rolamento_la": "6314-C3",
            "rolamento_lna": "6314-C3",
            "rpm_min": BAGS_FALLBACK_RPM_MIN,
            "rpm_max": BAGS_FALLBACK_RPM_MAX,
            "rpm_nominal": 2750,
            "velocidade_variavel": True,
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
            "velocidade_variavel": False,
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
            "velocidade_variavel": False,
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
        "velocidade_variavel": False,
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
        "velocidade_variavel": False,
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
        "velocidade_variavel": False,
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
    """Extrai TAG, ROL1/ROL2 e velocidade (RPM) do nome do arquivo de áudio.

    Reconhecimento totalmente independente de maiúsculas/minúsculas.
    ROL1 -> LNA (Lado Não Acoplado)
    ROL2 -> LA (Lado Acoplado)
    Velocidade válida (BAGS): inteiro entre 800 e 3600 RPM (ex: maombom060_rol1_2500).
    """
    stem = os.path.splitext(nome_arquivo)[0]
    nome_upper = stem.upper()

    match_tag = re.search(r"(MAO[A-Z]{3,5}\d{3})", nome_upper)
    tag_audio = match_tag.group(1) if match_tag else None

    match_rol = re.search(r"ROL[\s_-]*([12])(?![0-9A-Z])", nome_upper)
    if not match_rol:
        match_rol = re.search(r"ROL[\s_-]*([12])", nome_upper)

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

    # --- Extração da velocidade (RPM) para análise paralela de BAGS ---
    rpm_audio = None
    rpm_status = "ausente"  # 'ok', 'ausente', 'invalido'
    rpm_token_bruto = None

    def limpar_datas(texto):
        texto = re.sub(r"(?<!\d)20\d{2}[-_./]\d{2}[-_./]\d{2}(?!\d)", " ", texto)
        texto = re.sub(r"(?<!\d)\d{2}[-_./]\d{2}[-_./]20\d{2}(?!\d)", " ", texto)
        texto = re.sub(r"(?<!\d)20\d{6}(?!\d)", " ", texto)
        return texto

    # 1) Prioriza token imediatamente após ROL1/ROL2 (ex.: maombom060_rol1_2500)
    if match_rol:
        resto = nome_upper[match_rol.end() :]
        m_pos = re.match(r"^[\s_-]+([^\s_-]+)", resto)
        if m_pos:
            token = m_pos.group(1)
            resto_limpo = resto.lstrip(" _-")
            e_data_pura = re.match(
                r"^(?:20\d{2}[-_.]\d{2}[-_.]\d{2}|\d{2}[-_.]\d{2}[-_.]20\d{2}|20\d{6})$",
                resto_limpo,
            )
            if not e_data_pura:
                rpm_token_bruto = token
                m_val = re.fullmatch(r"(\d{3,4})(?:RPM)?", token)
                if m_val:
                    val = int(m_val.group(1))
                    if BAGS_RPM_MIN_VALIDO <= val <= BAGS_RPM_MAX_VALIDO:
                        rpm_audio = val
                        rpm_status = "ok"
                    else:
                        rpm_status = "invalido"
                else:
                    rpm_status = "invalido"

    # 2) Busca complementar caso a velocidade apareça antes de ROL1/ROL2
    if rpm_audio is None and rpm_status == "ausente":
        limpo = limpar_datas(nome_upper)
        if tag_audio:
            limpo = limpo.replace(tag_audio, " ")
        if match_rol:
            limpo = re.sub(r"ROL[\s_-]*[12]", " ", limpo)
        tokens = [t for t in re.split(r"[\s_-]+", limpo) if t]
        for token in tokens:
            m_val = re.fullmatch(r"(\d{3,4})(?:RPM)?", token)
            if m_val:
                val = int(m_val.group(1))
                if BAGS_RPM_MIN_VALIDO <= val <= BAGS_RPM_MAX_VALIDO:
                    rpm_audio = val
                    rpm_status = "ok"
                    rpm_token_bruto = token
                    break
            elif re.search(r"\d", token):
                rpm_status = "invalido"
                rpm_token_bruto = token

    return tag_audio, lado_coleta, rol_tag, rpm_audio, rpm_status, rpm_token_bruto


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


def aplicar_analise_paralela_bags(
    perfil, rpm_audio, rpm_status, rpm_token_bruto, audio_enviado
):
    """Ajusta o perfil dinamicamente para BAGS (velocidade variável).

    Demais bombas (BAGP, BAC) e motorredutores (BHS) permanecem inalterados.
    """
    perfil_ajustado = dict(perfil)
    perfil_ajustado["modo_contingencia_rpm"] = False
    perfil_ajustado["rpm_detectada_audio"] = None
    perfil_ajustado["aviso_rpm"] = None
    perfil_ajustado["rpm_faixa_str"] = (
        f"{perfil_ajustado['rpm_min']} a {perfil_ajustado['rpm_max']} RPM"
    )
    perfil_ajustado["rpm_tag_planilha"] = ""

    if not perfil_ajustado.get("velocidade_variavel", False):
        return perfil_ajustado

    if not audio_enviado:
        perfil_ajustado["rpm_faixa_str"] = (
            "Variável (padrão de contingência:"
            f" {BAGS_FALLBACK_RPM_MIN} a {BAGS_FALLBACK_RPM_MAX} RPM)"
        )
        return perfil_ajustado

    if rpm_audio is not None and rpm_status == "ok":
        rpm_min = max(100, rpm_audio - BAGS_TOLERANCIA_RPM)
        rpm_max = rpm_audio + BAGS_TOLERANCIA_RPM
        # Ajusta o passa-baixa da envoltória para garantir cobertura até 2x BPFI
        lp_dinamico = int(
            np.ceil((rpm_max / 60.0) * 4.94 * 2.4 / 50.0) * 50
        )
        perfil_ajustado["rpm_min"] = rpm_min
        perfil_ajustado["rpm_max"] = rpm_max
        perfil_ajustado["rpm_nominal"] = rpm_audio
        perfil_ajustado["lp_env"] = max(500, min(800, lp_dinamico))
        perfil_ajustado["rpm_detectada_audio"] = rpm_audio
        perfil_ajustado["modo_contingencia_rpm"] = False
        perfil_ajustado["rpm_faixa_str"] = (
            f"{rpm_min} a {rpm_max} RPM ({rpm_audio} ±{BAGS_TOLERANCIA_RPM})"
        )
        perfil_ajustado["rpm_tag_planilha"] = f" [{rpm_audio} RPM]"
    else:
        perfil_ajustado["rpm_min"] = BAGS_FALLBACK_RPM_MIN
        perfil_ajustado["rpm_max"] = BAGS_FALLBACK_RPM_MAX
        perfil_ajustado["rpm_nominal"] = 2750
        perfil_ajustado["lp_env"] = 650
        perfil_ajustado["modo_contingencia_rpm"] = True
        perfil_ajustado["rpm_faixa_str"] = (
            f"{BAGS_FALLBACK_RPM_MIN} a {BAGS_FALLBACK_RPM_MAX} RPM"
            " (Contingência)"
        )
        perfil_ajustado["rpm_tag_planilha"] = (
            f" [{BAGS_FALLBACK_RPM_MIN}-{BAGS_FALLBACK_RPM_MAX} RPM Contingência]"
        )
        if rpm_status == "invalido" and rpm_token_bruto:
            perfil_ajustado["aviso_rpm"] = (
                f"Velocidade inválida, incompleta ou corrompida na nomenclatura"
                f" do áudio (`{rpm_token_bruto}`). Aplicada faixa de"
                f" contingência de {BAGS_FALLBACK_RPM_MIN} a"
                f" {BAGS_FALLBACK_RPM_MAX} RPM para referência comparativa."
            )
        else:
            perfil_ajustado["aviso_rpm"] = (
                "Velocidade não informada na nomenclatura do áudio de BAGS."
                f" Aplicada faixa de contingência de {BAGS_FALLBACK_RPM_MIN} a"
                f" {BAGS_FALLBACK_RPM_MAX} RPM para referência comparativa."
            )

    return perfil_ajustado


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
    trecho,
    equipamento,
    mancal,
    rolamento,
    fator_crista,
    energia_db,
    snr_bpfo,
    snr_bpfi,
    snr_bsf,
    status_geral,
    caminho_pdf,
):
    """Envia os indicadores numéricos e o PDF em Base64 para o Google Sheets e Drive."""
    if not WEBHOOK_SHEETS_URL or "SUA_URL" in WEBHOOK_SHEETS_URL:
        return False, "", "URL do webhook não configurada."

    pdf_base64 = ""
    pdf_nome = os.path.basename(caminho_pdf)
    try:
        with open(caminho_pdf, "rb") as f:
            pdf_base64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Erro ao codificar PDF: {e}")

    payload = {
        "data_hora": data_hora,
        "os": os_formatada,
        "trecho": trecho,
        "equipamento": equipamento,
        "mancal": mancal,
        "rolamento": rolamento,
        "fator_crista": round(float(fator_crista), 2),
        "energia_db": round(float(energia_db), 2),
        "snr_bpfo": round(float(snr_bpfo), 2),
        "snr_bpfi": round(float(snr_bpfi), 2),
        "snr_bsf": round(float(snr_bsf), 2),
        "status": status_geral,
        "pdf_base64": pdf_base64,
        "pdf_nome": pdf_nome,
    }

    try:
        resp = requests.post(WEBHOOK_SHEETS_URL, json=payload, timeout=30)
        if resp.status_code == 200:
            try:
                dados_resp = resp.json()
                if dados_resp.get("status") == "sucesso":
                    return True, dados_resp.get("pdf_url", ""), ""
                return (
                    False,
                    "",
                    dados_resp.get("mensagem", "Erro no Apps Script."),
                )
            except Exception:
                return True, "", ""
        return False, "", f"HTTP {resp.status_code}"
    except Exception as e:
        print(f"Erro ao enviar para planilha: {e}")
        return False, "", str(e)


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
        fontsize=7.9,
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
    modo_contingencia_rpm = perfil.get("modo_contingencia_rpm", False)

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
            fontsize=8.0,
            fontweight="bold",
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.250,
            y_pos,
            val_e,
            color=cor_texto,
            fontsize=8.0,
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.555,
            y_pos,
            lbl_d,
            color=cor_subtexto,
            fontsize=8.0,
            fontweight="bold",
            va="center",
            ha="left",
            family=fonte,
        )
        ax.text(
            0.705,
            y_pos,
            val_d,
            color=cor_texto,
            fontsize=7.6 if len(val_d) > 24 else 8.0,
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
        fontsize=7.3,
        style="italic",
        va="center",
        ha="left",
        family=fonte,
    )

    # --- 4. SEÇÃO 2: INTEGRIDADE DAS PISTAS (BPFO, BPFI, BSF) ---
    ax.text(
        0.06,
        0.688,
        "2. AVALIAÇÃO ESPECTRAL POR COMPONENTE (INTEGRIDADE DAS PISTAS)",
        color=cor_navy,
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )

    y_card = 0.594
    for codigo in ["BPFO", "BPFI", "BSF"]:
        info = analise_pistas[codigo]
        alerta = info["suspeita_falha"]
        cor_status = "#b91c1c" if alerta else "#15803d"
        fundo_badge = "#fee2e2" if alerta else "#dcfce7"
        borda_card = "#fca5a5" if alerta else cor_borda

        ax.add_patch(
            FancyBboxPatch(
                (0.06, y_card),
                0.88,
                0.079,
                boxstyle="round,pad=0.006,rounding_size=0.008",
                facecolor="white",
                edgecolor=borda_card,
                linewidth=0.9,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (0.06, y_card),
                0.008,
                0.079,
                boxstyle="square,pad=0",
                facecolor=CORES_FALHA[codigo],
                edgecolor="none",
            )
        )

        titulo_comp = (
            f"{NOMES_COMPONENTES[codigo]} ({info['mult']:.2f}x)  •  Janela:"
            f" {info['f_low']:.2f} a {info['f_high']:.2f} Hz"
        )
        ax.text(
            0.082,
            y_card + 0.060,
            titulo_comp,
            color=cor_navy,
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha="left",
            family=fonte,
        )

        ax.add_patch(
            FancyBboxPatch(
                (0.755, y_card + 0.049),
                0.172,
                0.022,
                boxstyle="round,pad=0.003,rounding_size=0.006",
                facecolor=fundo_badge,
                edgecolor="none",
            )
        )
        ax.text(
            0.841,
            y_card + 0.060,
            info["badge"],
            color=cor_status,
            fontsize=7.3,
            fontweight="bold",
            va="center",
            ha="center",
            family=fonte,
        )

        texto_wrap = textwrap.fill(info["resumo_tecnico"], width=95)
        ax.text(
            0.082,
            y_card + 0.040,
            texto_wrap,
            color=cor_texto,
            fontsize=7.9,
            va="top",
            ha="left",
            family=fonte,
            linespacing=1.35,
        )
        y_card -= 0.094

    # --- 5. SEÇÃO 3: PARECER TÉCNICO CONSOLIDADO ---
    ax.text(
        0.06,
        0.384,
        "3. PARECER TÉCNICO CONSOLIDADO (PISTAS E LUBRIFICAÇÃO)",
        color=cor_navy,
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )

    houve_alerta = bool(pistas_com_alerta) or baixa_lubrificacao
    fundo_parecer = "#fff7ed" if houve_alerta else "#f0fdf4"
    borda_parecer = "#f97316" if houve_alerta else "#22c55e"
    cor_titulo_parecer = "#9a3412" if houve_alerta else "#166534"

    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.242),
            0.88,
            0.128,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            facecolor=fundo_parecer,
            edgecolor=borda_parecer,
            linewidth=1.1,
        )
    )

    if pistas_com_alerta:
        txt_pistas = (
            f"Integridade das Pistas: Foram identificados picos destacados em"
            f" {', '.join(pistas_com_alerta)}. O comportamento pode"
            " corresponder a início de falha no rolamento ou a interferência"
            " externa (cavitação, fluxo hidráulico ou carga mecânica"
            " adjacente)."
        )
    else:
        txt_pistas = (
            "Integridade das Pistas: Todas as pistas avaliadas (BPFO, BPFI e"
            " BSF) apresentaram-se íntegras, sem assinaturas periódicas de"
            " início de falha no espectro de envoltória."
        )

    if baixa_lubrificacao and aceita_lub:
        txt_lub = (
            "Condição de Lubrificação: Detectada falta de lubrificação"
            " (atrito/impulsividade elevada) em rolamento que aceita"
            " relubrificação. Deve ser feita a lubrificação e realizada uma"
            " nova auscultação."
        )
    elif baixa_lubrificacao and not aceita_lub:
        txt_lub = (
            "Condição de Lubrificação: Detectado indício de baixa lubrificação"
            " / atrito elevado, porém este rolamento é BLINDADO (não aceita"
            " relubrificação). Deve-se focar na avaliação de possíveis falhas"
            " mecânicas e acompanhar a evolução do ativo."
        )
    elif aceita_lub:
        txt_lub = (
            "Condição de Lubrificação: Parâmetros de atrito e impulsividade"
            " dentro da normalidade. Sem necessidade de intervenção imediata"
            " de lubrificação."
        )
    else:
        txt_lub = (
            "Condição de Lubrificação: Rolamento BLINDADO (não aceita"
            " lubrificação), operando com níveis estáveis e sem indícios de"
            " falta de lubrificação."
        )

    titulo_cond = (
        "CONDIÇÃO GERAL: ATENÇÃO — VERIFICAÇÃO EM CAMPO EXIGIDA"
        if houve_alerta
        else "CONDIÇÃO GERAL: SAUDÁVEL — OPERAÇÃO NORMAL"
    )
    ax.text(
        0.08,
        0.352,
        titulo_cond,
        color=cor_titulo_parecer,
        fontsize=8.8,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )
    ax.text(
        0.08,
        0.332,
        textwrap.fill(txt_pistas, width=96),
        color=cor_texto,
        fontsize=8.0,
        va="top",
        ha="left",
        family=fonte,
        linespacing=1.35,
    )
    ax.text(
        0.08,
        0.282,
        textwrap.fill(txt_lub, width=96),
        color=cor_texto,
        fontsize=8.0,
        va="top",
        ha="left",
        family=fonte,
        linespacing=1.35,
    )

    # --- 6. SEÇÃO 4: DIRETRIZES E EXIGÊNCIAS DE CAMPO ---
    ax.text(
        0.06,
        0.214,
        "4. DIRETRIZES E EXIGÊNCIAS TÉCNICAS DE MANUTENÇÃO",
        color=cor_navy,
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="left",
        family=fonte,
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.072),
            0.88,
            0.128,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            facecolor=cor_fundo_card,
            edgecolor=cor_borda,
            linewidth=0.9,
        )
    )

    acoes = []
    if modo_contingencia_rpm:
        acoes.append(
            "• ROTAÇÃO DE CONTINGÊNCIA (BAGS): Velocidade ausente ou inválida"
            " no nome do áudio; aplicada faixa de referência"
            f" {BAGS_FALLBACK_RPM_MIN}–{BAGS_FALLBACK_RPM_MAX} RPM. Para maior"
            " precisão, incluir a RPM no nome do arquivo."
        )
    if baixa_lubrificacao and aceita_lub:
        acoes.append(
            "• LUBRIFICAÇÃO OBRIGATÓRIA: Executar a lubrificação do rolamento"
            " conforme plano técnico e realizar nova auscultação logo após a"
            " estabilização."
        )
    elif baixa_lubrificacao and not aceita_lub:
        acoes.append(
            "• ROLAMENTO BLINDADO — FOCO EM FALHAS: Como o rolamento é"
            " blindado e não permite relubrificação, focar na avaliação de"
            " possíveis falhas e programar acompanhamento preditivo."
        )
    if pistas_com_alerta or baixa_lubrificacao:
        acoes.append(
            "• NOVA AUSCULTAÇÃO EXIGIDA: Repetir a coleta com o sensor"
            " firmemente apoiado no mancal (mín. 10 segundos) para confirmar"
            " se há falha real ou pico de fonte externa."
        )
    else:
        acoes.append(
            "• MANUTENÇÃO PREVENTIVA: Manter o ativo no ciclo normal de"
            " acompanhamento preditivo periódico."
        )
    acoes.append(
        "• RASTREABILIDADE: Manter o registro desta inspeção (OS"
        f" {os_formatada}) na planilha de controle operacional da unidade."
    )

    fonte_acao = 7.5 if len(acoes) >= 4 else 8.0
    passo_linha = 0.0125 if len(acoes) >= 4 else 0.014
    y_acao = 0.191
    for acao in acoes:
        wrapped = textwrap.fill(acao, width=102 if len(acoes) >= 4 else 96)
        n_linhas = wrapped.count("\n") + 1
        ax.text(
            0.08,
            y_acao,
            wrapped,
            color=cor_texto,
            fontsize=fonte_acao,
            va="top",
            ha="left",
            family=fonte,
            linespacing=1.28,
        )
        y_acao -= (n_linhas * passo_linha) + 0.007

    # --- 7. RODAPÉ CENTRALIZADO ---
    ax.plot([0.06, 0.94], [0.052, 0.052], color=cor_borda, linewidth=0.8)
    ax.text(
        0.50,
        0.032,
        "Documento gerado automaticamente • Sistema de Manutenção Preditiva"
        " VINCI Airports — Manaus (MAO)",
        color=cor_subtexto,
        fontsize=7.5,
        va="center",
        ha="center",
        family=fonte,
    )

    return fig


def processar_automatico(
    caminho_audio, trecho, os_formatada, perfil, lado_coleta, rol_tag, logo_img
):
    nome_arquivo = os.path.basename(caminho_audio)
    agora_manaus = obter_agora_manaus()
    data_assinatura = agora_manaus.strftime("%d/%m/%Y às %H:%M:%S (Manaus)")

    tipo = perfil["tipo"]
    subtipo = perfil["subtipo"]
    trecho_bhs = perfil.get("trecho_bhs")
    rpm_min = perfil["rpm_min"]
    rpm_max = perfil["rpm_max"]
    rpm_faixa_str = perfil.get("rpm_faixa_str", f"{rpm_min} a {rpm_max} RPM")
    rpm_tag_planilha = perfil.get("rpm_tag_planilha", "")
    aceita_lub = perfil["aceita_lubrificacao"]

    modelo_rol = (
        perfil["rolamento_la"]
        if lado_coleta == "LA"
        else perfil["rolamento_lna"]
    )
    multiplicadores, rolamento_label = obter_multiplicadores_rolamento(
        modelo_rol
    )

    y, sr = librosa.load(caminho_audio, sr=None)
    sinal_isolado, envelope, low_ef, high_ef = isolar_envelope_rolamento(
        y, sr, perfil["lowcut"], perfil["highcut"], perfil["lp_env"]
    )

    n_fft = 2048
    D = librosa.stft(sinal_isolado, n_fft=n_fft, hop_length=512)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    fft_freqs, fft_mag = calcular_espectro_welch_mediana(envelope, sr)
    analise_pistas = analisar_espectro_envoltoria(
        fft_freqs, fft_mag, rpm_min, rpm_max, multiplicadores
    )

    xlim_max = max(350.0, analise_pistas["BPFI"]["f_high"] * 2.15)

    # --- PÁGINA 1: GRÁFICOS EM FORMATO A4 PADRONIZADO ---
    fig_graficos = plt.figure(figsize=(8.27, 11.69), facecolor="white")

    aplicar_cabecalho_graficos(
        fig=fig_graficos,
        logo_img=logo_img,
        data_assinatura=data_assinatura,
        tipo=tipo,
        subtipo=subtipo,
        trecho=trecho,
        os_formatada=os_formatada,
        lado_coleta=lado_coleta,
        rol_tag=rol_tag,
        rolamento_label=rolamento_label,
        rpm_faixa_str=rpm_faixa_str,
        nome_arquivo=nome_arquivo,
    )

    ax1 = fig_graficos.add_subplot(3, 1, 1)
    tempo = np.linspace(0, len(y) / sr, len(envelope))
    ax1.plot(tempo, envelope, color="#0284c7", alpha=0.9, linewidth=0.9)
    ax1.set_title(
        "1. Envelope Isolado de Rolamento (Banda"
        f" {low_ef:.0f} Hz - {high_ef:.0f} Hz)",
        fontsize=9.5,
        fontweight="bold",
        color="#0a1f3d",
    )
    ax1.set_ylabel("Amplitude", fontsize=8.5)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = fig_graficos.add_subplot(3, 1, 2)
    img = librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="log", cmap="magma", ax=ax2
    )
    ax2.set_ylim(low_ef, high_ef)
    ax2.set_title(
        "2. Espectrograma Isolado (Faixa de Rolamento:"
        f" {low_ef:.0f} Hz - {high_ef:.0f} Hz)",
        fontsize=9.5,
        fontweight="bold",
        color="#0a1f3d",
    )
    ax2.set_xlabel("Tempo (s)", fontsize=8.5)
    ax2.set_ylabel("Freq (Hz)", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    cbar = plt.colorbar(img, ax=ax2, format="%+2.0f dB")
    cbar.ax.tick_params(labelsize=7.5)

    ax3 = fig_graficos.add_subplot(3, 1, 3)
    ax3.plot(
        fft_freqs,
        fft_mag,
        color="#0f172a",
        linewidth=1.1,
        label="Envoltória (Welch Mediana)",
        zorder=3,
    )

    for codigo, info in analise_pistas.items():
        cor = CORES_FALHA.get(codigo, "black")
        f_low, f_high = info["f_low"], info["f_high"]

        ax3.axvspan(
            f_low,
            f_high,
            color=cor,
            alpha=0.16,
            zorder=1,
            label=f"{codigo} ({f_low:.0f}-{f_high:.0f} Hz)",
        )
        ax3.axvline(
            x=f_high,
            color=cor,
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            zorder=2,
        )
        ax3.axvspan(f_low * 2, f_high * 2, color=cor, alpha=0.07, zorder=1)
        ax3.axvline(
            x=f_high * 2,
            color=cor,
            linestyle=":",
            alpha=0.5,
            linewidth=1,
            zorder=2,
        )

        if info["suspeita_falha"]:
            ax3.scatter(
                [info["freq_dominante"]],
                [info["pico_dominante"]],
                color=cor,
                s=45,
                zorder=5,
                edgecolors="black",
            )
            ax3.annotate(
                f"{codigo}: {info['freq_dominante']:.1f} Hz",
                xy=(info["freq_dominante"], info["pico_dominante"]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color=cor,
            )

    ax3.set_title(
        f"3. Espectro de Envoltória — Welch/Mediana | Rolamento:"
        f" {rolamento_label} ({rpm_faixa_str})",
        fontsize=9.2,
        fontweight="bold",
        color="#0a1f3d",
    )
    ax3.set_xlabel("Frequência (Hz)", fontsize=8.5)
    ax3.set_ylabel("Amplitude", fontsize=8.5)
    ax3.set_xlim(0, xlim_max)
    ax3.tick_params(labelsize=8)
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="upper right", framealpha=0.92, fontsize=7.5)

    fig_graficos.subplots_adjust(
        left=0.11, right=0.94, top=0.825, bottom=0.055, hspace=0.42
    )

    # --- INDICADORES DE LUBRIFICAÇÃO / IMPULSIVIDADE ---
    rms_env = np.sqrt(np.mean(envelope**2))
    pico_env = np.max(envelope)
    fator_crista = (pico_env / rms_env) if rms_env > 0 else 0.0

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    idx_lub = np.where((freqs >= low_ef) & (freqs <= min(high_ef, 5000)))[0]
    energia_lubrificacao = (
        float(np.mean(S_db[idx_lub, :])) if len(idx_lub) > 0 else -100.0
    )

    baixa_lubrificacao = (fator_crista > 6.0) or (energia_lubrificacao > -32.0)
    pistas_com_alerta = [
        cod for cod, dados in analise_pistas.items() if dados["suspeita_falha"]
    ]

    if pistas_com_alerta and (baixa_lubrificacao and aceita_lub):
        status_geral = (
            f"ALERTA ({', '.join(pistas_com_alerta)} + Baixa Lubrificação):"
            " Pode ser início de falha ou pico externo; lubrificar e realizar"
            " nova auscultação."
        )
    elif pistas_com_alerta and (baixa_lubrificacao and not aceita_lub):
        status_geral = (
            f"ALERTA ({', '.join(pistas_com_alerta)} + Baixa Lubrificação): O"
            " rolamento é blindado — focar na avaliação de possíveis falhas e"
            " realizar nova auscultação."
        )
    elif pistas_com_alerta:
        status_geral = (
            f"ALERTA ({', '.join(pistas_com_alerta)}): Pode ser início de"
            " falha ou pico de outra fonte — EXIGIDA nova auscultação para"
            " confirmação."
        )
    elif baixa_lubrificacao and aceita_lub:
        status_geral = (
            "PISTAS ÍNTEGRAS | ALERTA LUBRIFICAÇÃO: Deve ser feita a"
            " lubrificação e realizar uma nova auscultação."
        )
    elif baixa_lubrificacao and not aceita_lub:
        status_geral = (
            "PISTAS ÍNTEGRAS | ALERTA LUBRIFICAÇÃO (ROLAMENTO BLINDADO): Focar"
            " na avaliação de possíveis falhas e realizar nova auscultação."
        )
    else:
        status_geral = (
            "SAUDÁVEL: Pistas íntegras e sem sinais de início de falha ou"
            " baixa lubrificação."
        )

    # --- PÁGINA 2: LAUDO TÉCNICO CENTRALIZADO ---
    fig_laudo = gerar_pagina_laudo(
        trecho=trecho,
        os_formatada=os_formatada,
        perfil=perfil,
        lado_coleta=lado_coleta,
        rol_tag=rol_tag,
        rolamento_analisado=rolamento_label,
        nome_arquivo=nome_arquivo,
        data_assinatura=data_assinatura,
        rpm_faixa_str=rpm_faixa_str,
        low_ef=low_ef,
        high_ef=high_ef,
        fator_crista=fator_crista,
        analise_pistas=analise_pistas,
        pistas_com_alerta=pistas_com_alerta,
        baixa_lubrificacao=baixa_lubrificacao,
        logo_img=logo_img,
    )

    # --- UNIFICAR EM UM ÚNICO PDF (2 PÁGINAS A4) ---
    os_limpa = os_formatada.replace(".", "")
    sufixo_rpm = (
        f"_{perfil['rpm_detectada_audio']}RPM"
        if perfil.get("rpm_detectada_audio")
        else ""
    )
    caminho_pdf_unificado = (
        f"VINCI_{trecho}_OS{os_limpa}_{lado_coleta}_{rol_tag}{sufixo_rpm}_Relatorio.pdf"
    )
    with PdfPages(caminho_pdf_unificado) as pdf:
        pdf.savefig(fig_graficos)
        pdf.savefig(fig_laudo)

    plt.close(fig_graficos)
    plt.close(fig_laudo)

    equip_planilha = (
        f"{tipo} — {subtipo} ({trecho_bhs})"
        if trecho_bhs
        else f"{tipo} — {subtipo}{rpm_tag_planilha}"
    )
    mancal_planilha = f"{lado_coleta} ({rol_tag})"

    salvou_ok, link_pdf_drive, erro_planilha = enviar_para_planilha(
        data_hora=data_assinatura,
        os_formatada=os_formatada,
        trecho=trecho,
        equipamento=equip_planilha,
        mancal=mancal_planilha,
        rolamento=rolamento_label,
        fator_crista=fator_crista,
        energia_db=energia_lubrificacao,
        snr_bpfo=analise_pistas["BPFO"]["snr_max"],
        snr_bpfi=analise_pistas["BPFI"]["snr_max"],
        snr_bsf=analise_pistas["BSF"]["snr_max"],
        status_geral=status_geral,
        caminho_pdf=caminho_pdf_unificado,
    )

    return (
        caminho_pdf_unificado,
        status_geral,
        data_assinatura,
        rolamento_label,
        rpm_faixa_str,
        salvou_ok,
        link_pdf_drive,
        erro_planilha,
    )


# ==============================================================================
# INTERFACE PRINCIPAL DO APLICATIVO
# ==============================================================================
logo_vinci = carregar_logo_vinci()

col_logo, col_header = st.columns([1, 3.2], vertical_alignment="center")
with col_logo:
    if logo_vinci is not None:
        st.image(logo_vinci, use_container_width=True)
    else:
        st.markdown(
            """
            <div style="background:#0f294a;border:1px solid #38bdf8;border-radius:8px;padding:10px;text-align:center;">
                <div style="font-size:16px;font-weight:800;letter-spacing:2px;color:#ffffff;">VINCI</div>
                <div style="font-size:9px;letter-spacing:1px;color:#7dd3fc;">AIRPORTS OPS</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_header:
    st.markdown(
        """
        <div class="aero-banner" style="margin-bottom:0;">
            <div class="aero-tag">✈️ MANAUS • OPERAÇÃO AEROPORTUÁRIA • MANUTENÇÃO PREDITIVA</div>
            <div class="aero-title">Análise Acústica de Rolamentos</div>
            <div class="aero-sub">Monitoramento preditivo e emissão de laudos técnicos — Aeroporto Internacional de Manaus.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# --- 1. ENTRADAS DO TÉCNICO: TAG E NÚMERO DA OS ---
col_tag, col_os = st.columns([1.4, 1])
with col_tag:
    trecho_input = st.text_input(
        "📍 Código da Tag (Ex: MAOMBOM061 ou MAOESLP054):",
        value="",
        max_chars=12,
        placeholder="EX: MAOMBOM061",
    )
    trecho_selecionado = trecho_input.upper().strip()

with col_os:
    os_input = st.text_input(
        "📋 Número da OS (6 dígitos, sem ponto):",
        value="",
        max_chars=7,
        placeholder="EX: 123456",
    )
    os_formatada, os_valida = formatar_os(os_input)
    if os_input:
        if os_valida:
            st.caption(f"✅ OS formatada: **{os_formatada}**")
        else:
            st.caption("⚠️ Informe exatamente 6 dígitos numéricos (ex.: 123456).")

# Fallback de tipo apenas se a tag não estiver no cadastro
tipo_ativo_manual = "Bomba"
if trecho_selecionado and trecho_selecionado not in CADASTRO_ATIVOS:
    tipo_ativo_manual = st.radio(
        "⚙️ Tag não cadastrada — selecione o tipo de equipamento:",
        options=["Bomba", "Motorredutor"],
        horizontal=True,
    )

perfil_base = obter_perfil_ativo(trecho_selecionado, tipo_ativo_manual)

# --- 2. UPLOAD DE ÁUDIO ---
uploaded_file = st.file_uploader(
    "🎙️ Selecione o áudio do estetoscópio (.mp3, .wav ou .mpeg)",
    type=["mp3", "wav", "mpeg"],
)

# --- 3. INTERTRAVAMENTO AUTOMÁTICO (TAG + ROL1/ROL2) E LEITURA DE RPM (BAGS) ---
tag_audio, lado_coleta, rol_tag = (None, None, None)
rpm_audio, rpm_status, rpm_token_bruto = (None, "ausente", None)
intertravamento_ok = False
erros_intertravamento = []

if uploaded_file is not None:
    (
        tag_audio,
        lado_coleta,
        rol_tag,
        rpm_audio,
        rpm_status,
        rpm_token_bruto,
    ) = extrair_metadados_audio(uploaded_file.name)

    if trecho_selecionado:
        if tag_audio is None:
            if trecho_selecionado not in uploaded_file.name.upper():
                erros_intertravamento.append(
                    "**Inconsistência de Identificação:** Não foi possível"
                    f" localizar a tag informada (`{trecho_selecionado}`) na"
                    f" nomenclatura do arquivo de áudio (`{uploaded_file.name}`)."
                    " Verifique o código digitado ou padronize o nome do"
                    " arquivo antes de prosseguir."
                )
        elif tag_audio != trecho_selecionado:
            erros_intertravamento.append(
                "**Inconsistência de Identificação:** A tag informada"
                f" (`{trecho_selecionado}`) não corresponde à tag detectada no"
                f" arquivo de áudio (`{tag_audio}`). Verifique o código"
                " inserido ou selecione o arquivo correspondente ao ativo."
            )

    if lado_coleta is None:
        erros_intertravamento.append(
            "**Nomenclatura Incompleta:** O arquivo de áudio"
            f" (`{uploaded_file.name}`) não identifica o mancal avaliado"
            " (`ROL1` para LNA ou `ROL2` para LA). Padronize o nome do"
            " arquivo para habilitar a emissão do laudo."
        )

    if erros_intertravamento:
        for msg in erros_intertravamento:
            st.error(f"🚫 {msg}")
    elif trecho_selecionado:
        intertravamento_ok = True

# Aplica a análise paralela de velocidade variável exclusivamente para as BAGS
perfil_ativo = aplicar_analise_paralela_bags(
    perfil=perfil_base,
    rpm_audio=rpm_audio,
    rpm_status=rpm_status,
    rpm_token_bruto=rpm_token_bruto,
    audio_enviado=(uploaded_file is not None),
)
tipo_ativo = perfil_ativo["tipo"]

# Aviso não bloqueante para BAGS em modo de contingência
if (
    trecho_selecionado
    and not erros_intertravamento
    and perfil_ativo.get("aviso_rpm")
):
    st.warning(f"⚠️ **Análise BAGS (Contingência):** {perfil_ativo['aviso_rpm']}")

# --- PAINEL DE PRÉ-VISUALIZAÇÃO DO ATIVO ---
if trecho_selecionado and not erros_intertravamento:
    lub_texto = (
        "Aceita lubrificação"
        if perfil_ativo["aceita_lubrificacao"]
        else "Não (Rolamento Blindado)"
    )
    origem_tag = (
        "Tag cadastrada no sistema"
        if perfil_ativo["cadastrado"]
        else "Tag não cadastrada (usando faixa padrão)"
    )
    detalhe_bhs = (
        f" • **Trecho BHS:** `{perfil_ativo['trecho_bhs']}`"
        if perfil_ativo["trecho_bhs"]
        else ""
    )

    if lado_coleta is not None:
        rol_selecionado = (
            perfil_ativo["rolamento_la"]
            if lado_coleta == "LA"
            else perfil_ativo["rolamento_lna"]
        )
        mults_preview, rol_label_preview = obter_multiplicadores_rolamento(
            rol_selecionado
        )
        fr_min = perfil_ativo["rpm_min"] / 60.0
        fr_max = perfil_ativo["rpm_max"] / 60.0
        lado_extenso = (
            "LA — Lado Acoplado (ROL2)"
            if lado_coleta == "LA"
            else "LNA — Lado Não Acoplado (ROL1)"
        )

        st.info(
            f"**Ativo:** {tipo_ativo} ({perfil_ativo['subtipo']}){detalhe_bhs}\n\n"
            f"**Mancal Detectado:** `{lado_extenso}` • **Rolamento:**"
            f" `{rol_label_preview}` • **Lubrificação:** {lub_texto}\n\n"
            f"**Rotação:** {perfil_ativo['rpm_faixa_str']} | **Janelas:** "
            f"BPFO `{mults_preview['BPFO']*fr_min:.1f}–{mults_preview['BPFO']*fr_max:.1f} Hz` • "
            f"BPFI `{mults_preview['BPFI']*fr_min:.1f}–{mults_preview['BPFI']*fr_max:.1f} Hz` • "
            f"BSF `{mults_preview['BSF']*fr_min:.1f}–{mults_preview['BSF']*fr_max:.1f} Hz`\n\n"
            f"*{origem_tag}*"
        )
    else:
        dica_upload = (
            "*Bomba de velocidade variável (BAGS): envie o áudio com `ROL1`/`ROL2`"
            " e a velocidade no nome (ex.: `maombom060_rol1_2500`). Caso a"
            " velocidade esteja ausente ou inválida, será aplicada a faixa de"
            f" contingência {BAGS_FALLBACK_RPM_MIN}–{BAGS_FALLBACK_RPM_MAX} RPM.*"
            if perfil_ativo.get("velocidade_variavel")
            else "*Envie o áudio com ROL1 (LNA) ou ROL2 (LA) no nome para detecção"
            " automática do mancal.*"
        )
        st.info(
            f"**Ativo:** {tipo_ativo} ({perfil_ativo['subtipo']}){detalhe_bhs} •"
            f" **Rotação:** {perfil_ativo['rpm_faixa_str']} •"
            f" **Lubrificação:** {lub_texto}\n\n{dica_upload}"
        )

# --- 4. CONTROLE DE ESTADO E BOTÕES ---
if "pdf_bytes" not in st.session_state:
    st.session_state["pdf_bytes"] = None
    st.session_state["pdf_nome"] = None
    st.session_state["ultimo_resumo"] = None
    st.session_state["salvou_ok"] = None
    st.session_state["link_drive"] = ""
    st.session_state["erro_planilha"] = ""

if st.button("🚀 Gerar Relatório Técnico"):
    if not trecho_selecionado:
        st.error(
            "⚠️ **Campo Obrigatório:** Informe o código da Tag do equipamento"
            " antes de gerar o laudo."
        )
    elif not os_valida:
        st.error(
            "⚠️ **OS Inválida:** Informe o número da Ordem de Serviço com"
            " exatamente 6 dígitos numéricos (ex.: 123456)."
        )
    elif uploaded_file is None:
        st.error(
            "⚠️ **Arquivo Ausente:** Selecione o arquivo de áudio"
            " (.mp3, .wav ou .mpeg) antes de prosseguir."
        )
    elif not intertravamento_ok:
        st.error(
            "🚫 **Emissão Bloqueada:** Resolva a inconsistência de"
            " identificação indicada acima antes de gerar o laudo técnico."
        )
    else:
        caminho_temp = uploaded_file.name
        with open(caminho_temp, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner(
            f"Analisando {trecho_selecionado} — OS {os_formatada}"
            f" ({lado_coleta}/{rol_tag}) e registrando na planilha..."
        ):
            (
                pdf_gerado,
                status,
                emissao_str,
                rol_usado,
                rpm_usada_str,
                salvou_ok,
                link_pdf_drive,
                erro_planilha,
            ) = processar_automatico(
                caminho_temp,
                trecho_selecionado,
                os_formatada,
                perfil_ativo,
                lado_coleta,
                rol_tag,
                logo_vinci,
            )

        with open(pdf_gerado, "rb") as file:
            st.session_state["pdf_bytes"] = file.read()
        st.session_state["pdf_nome"] = pdf_gerado
        st.session_state["salvou_ok"] = salvou_ok
        st.session_state["link_drive"] = link_pdf_drive
        st.session_state["erro_planilha"] = erro_planilha
        st.session_state["ultimo_resumo"] = (
            f"**OS:** `{os_formatada}` | **Tag:** `{trecho_selecionado}` |"
            f" **Ativo:** {tipo_ativo} ({perfil_ativo['subtipo']})\n\n"
            f"**Mancal:** `{lado_coleta} ({rol_tag})` — `{rol_usado}` |"
            f" **Rotação:** {rpm_usada_str} | **Emissão:** {emissao_str}\n\n"
            f"**Diagnóstico:** {status}"
        )

if st.session_state["pdf_bytes"] is not None:
    if st.session_state["salvou_ok"]:
        msg_sucesso = (
            "✅ Relatório emitido, registrado na planilha e salvo no Google"
            " Drive!"
        )
        if st.session_state["link_drive"]:
            msg_sucesso += (
                f" [Abrir PDF no Drive]({st.session_state['link_drive']})"
            )
        st.success(msg_sucesso)
    else:
        st.warning(
            "⚠️ Relatório PDF gerado, mas houve falha ao registrar na planilha:"
            f" `{st.session_state['erro_planilha']}`"
        )

    st.info(st.session_state["ultimo_resumo"])

    st.download_button(
        label="🖨️ Baixar / Imprimir Relatório Completo (PDF - 2 Páginas)",
        data=st.session_state["pdf_bytes"],
        file_name=st.session_state["pdf_nome"],
        mime="application/pdf",
        use_container_width=True,
    )
