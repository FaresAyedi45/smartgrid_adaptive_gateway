"""Tableau de bord salle de contrôle SCADA — Couche de Communication Smart Grid pilotée par Modèle IA."""

from __future__ import annotations

import html
import time
from typing import Any

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import config
from simulator import SCENARIOS, SmartGridSimulator, generate_executive_chart, run_full_benchmark

st.set_page_config(
    page_title="Passerelle de Communication Adaptative — Couche de Communication Smart Grid",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palette industrielle sobre
COL_BG = "#F8FAFC"
COL_CARD = "#FFFFFF"
COL_BORDER = "#E2E8F0"
COL_RED = "#DC2626"
COL_RED_BG = "#FEF2F2"
COL_GREEN = "#059669"
COL_GREEN_BG = "#ECFDF5"
COL_SLATE = "#0F172A"
COL_BLUE = "#1E3A8A"
COL_ROYAL = "#2563EB"
COL_BLUE_BG = "#EFF6FF"
COL_AMBER = "#D97706"
COL_AMBER_BG = "#FFFBEB"
COL_MUTED = "#64748B"

SCENARIO_SPECS: list[dict[str, str]] = [
    {
        "key": "S1_Normal",
        "title": "S1 : Fonctionnement Normal",
        "short_btn": "S1 : Normal",
        "desc": "Trafic fluide et ligne saine. Tous les messages passent sans encombre : le Modèle IA reste en veille.",
        "color": COL_GREEN,
        "bg": COL_GREEN_BG,
    },
    {
        "key": "S2_Congestion",
        "title": "S2 : Congestion (Pic de Trafic)",
        "short_btn": "S2 : Congestion",
        "desc": "Trop de compteurs envoient leurs données en même temps : l'autoroute réseau se bouche.",
        "color": COL_AMBER,
        "bg": COL_AMBER_BG,
    },
    {
        "key": "S3_Degradation_Lien",
        "title": "S3 : Dégradation de la Ligne (Bruit CPL)",
        "short_btn": "S3 : Bruit CPL",
        "desc": "Interférences fortes sur le câble électrique : le signal chute et les messages se perdent.",
        "color": COL_ROYAL,
        "bg": COL_BLUE_BG,
    },
    {
        "key": "S4_Attaque_DoS",
        "title": "S4 : Attaque par Déni de Service (DoS)",
        "short_btn": "S4 : Attaque DoS",
        "desc": "Inondation massive de faux messages pour saturer et paralyser la passerelle.",
        "color": COL_RED,
        "bg": COL_RED_BG,
    },
]

SCENARIO_KEY_TO_FULL_FR = {item["key"]: item["title"] for item in SCENARIO_SPECS}

CLASS_LABELS_FULL_FR = {
    0: "Fonctionnement Normal",
    1: "Congestion (Pic de Trafic)",
    2: "Dégradation de la Ligne (Bruit CPL)",
    3: "Attaque par Déni de Service (DoS)",
}

SCENARIO_PEDAGOGY = {
    "S1_Normal": {
        "what": "Les équipements du quartier envoient un flux modéré (environ 80 paquets/s) sur une ligne à Courants Porteurs en Ligne (CPL) de bonne qualité.",
        "classic": "La ligne n'étant pas saturée, la File Premier Arrivé, Premier Servi (FIFO) suffit à livrer les messages sous 50 ms.",
        "ai": "Il confirme l'état sain du réseau et laisse ses trois mécanismes de protection en veille pour fonctionner à coût nul.",
    },
    "S2_Congestion": {
        "what": "Un pic d'activité (environ 200 paquets/s) dépasse la capacité de la ligne principale (130 paquets/s) : la file d'attente déborde.",
        "classic": "Les alertes urgentes restent bloquées derrière des centaines de relevés de compteurs domestiques et dépassent largement les 50 ms.",
        "ai": "Il active la Qualité de Service (QoS) prioritaire et le Filtrage Local en Périphérie (Edge) pour bloquer les relevés compteurs redondants.",
    },
    "S3_Degradation_Lien": {
        "what": "Des perturbations électromagnétiques dégradent la ligne à Courants Porteurs en Ligne (CPL) : le Rapport Signal sur Bruit (SNR) chute et des paquets se perdent.",
        "classic": "Il continue d'envoyer les alertes de panne sur la ligne bruitée sans itinéraire de secours, entraînant pertes et retards.",
        "ai": "Il détecte la chute du Rapport Signal sur Bruit (SNR) et dévie uniquement les alertes vitales vers le réseau mobile 4G/5G.",
    },
    "S4_Attaque_DoS": {
        "what": "Une Attaque par Déni de Service (DoS) inonde le concentrateur avec plus de 350 paquets/s de faux relevés répétitifs.",
        "classic": "La File Premier Arrivé, Premier Servi (FIFO) est noyée sous les faux paquets : la majorité des alertes électriques est perdue.",
        "ai": "Il isole le trafic malveillant grâce au Filtrage Local en Périphérie (Edge) et réserve la voie prioritaire aux Relais de Protection Électrique (IED / PMU).",
    },
}


@st.cache_resource
def load_model_artifact() -> dict[str, Any]:
    """Charge une seule fois le modèle unique final depuis artifacts/best_model.pkl."""
    return joblib.load(config.BEST_MODEL_PATH)


@st.cache_data
def load_scenario_report() -> pd.DataFrame:
    """Charge le rapport comparatif réel des 4 scénarios."""
    return pd.read_csv(config.SCENARIO_REPORT_PATH)


@st.cache_data
def load_benchmark_results() -> pd.DataFrame:
    """Charge le tableau Recherche et Développement (R&D) des 10 algorithmes."""
    return pd.read_csv(config.BENCHMARK_CSV_PATH)


def inject_industrial_css(transition_id: int, flash_active: bool) -> None:
    """Injecte le style salle de contrôle SCADA, la barre d'onglets et l'animation temporaire."""
    flash_css = ""
    if flash_active:
        flash_css = f"""
        @keyframes flash-highlight-{transition_id} {{
            0%, 100% {{
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
                transform: translateY(0px);
            }}
            50% {{
                box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.28), 0 8px 20px rgba(15, 23, 42, 0.14);
                transform: translateY(-1px);
            }}
        }}
        .scada-flash-card-{transition_id} {{
            animation: flash-highlight-{transition_id} 0.7s ease-in-out 4;
        }}
        """

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {COL_BG};
            color: {COL_SLATE};
        }}
        .scada-header {{
            background: #FFFFFF;
            border: 1px solid {COL_BORDER};
            border-left: 6px solid {COL_BLUE};
            border-radius: 12px;
            padding: 1.15rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
        }}
        .scada-layer-badge {{
            display: inline-block;
            background-color: {COL_BLUE};
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            padding: 0.28rem 0.85rem;
            border-radius: 6px;
            margin-bottom: 0.5rem;
        }}
        .scada-header h1 {{
            margin: 0;
            font-size: 1.68rem;
            font-weight: 800;
            color: {COL_SLATE};
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        .scada-header p {{
            margin: 0.4rem 0 0 0;
            font-size: 1.05rem;
            font-weight: 500;
            color: #334155;
        }}
        /* Barre des 4 onglets style navigation d'ingénierie */
        div[data-baseweb="tab-list"] {{
            display: flex !important;
            flex-wrap: nowrap !important;
            width: 100% !important;
            gap: 8px;
            background-color: #F1F5F9;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid {COL_BORDER};
            margin-bottom: 0.75rem;
        }}
        div[data-baseweb="tab-highlight"],
        div[data-baseweb="tab-border"] {{
            display: none !important;
        }}
        button[data-baseweb="tab"] {{
            flex: 1 1 0% !important;
            min-width: 0 !important;
            justify-content: center;
            background-color: #FFFFFF !important;
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 0.90rem !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            padding: 0.58rem 0.55rem !important;
            white-space: normal !important;
            text-align: center !important;
            transition: all 0.18s ease !important;
        }}
        button[data-baseweb="tab"] p {{
            font-size: 0.90rem !important;
            font-weight: 600 !important;
            color: inherit !important;
            margin: 0 !important;
            line-height: 1.25 !important;
        }}
        button[data-baseweb="tab"]:hover {{
            background-color: #EFF6FF !important;
            border-color: {COL_ROYAL} !important;
            color: {COL_SLATE} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {COL_SLATE} !important;
            color: #FFFFFF !important;
            border-color: {COL_SLATE} !important;
            border-bottom: 3px solid {COL_GREEN} !important;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.16) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] p {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        /* Nouveau style de titre de section sans numérotation */
        .scada-sec-wrap {{
            margin: 1.35rem 0 0.85rem 0;
        }}
        .scada-sec-top {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.42rem;
        }}
        .scada-sec-tag {{
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #FFFFFF;
            padding: 0.18rem 0.55rem;
            border-radius: 5px;
            text-transform: uppercase;
            flex-shrink: 0;
        }}
        .scada-sec-title {{
            font-size: 1.30rem;
            font-weight: 800;
            color: {COL_SLATE};
            line-height: 1.2;
        }}
        .scada-sec-explain {{
            background-color: {COL_BLUE_BG};
            padding: 8px 14px;
            border-radius: 0 8px 8px 0;
            font-size: 1.00rem;
            font-weight: 500;
            color: #1E293B;
            line-height: 1.42;
        }}
        .scada-sc-card {{
            border-radius: 10px;
            padding: 0.80rem 0.90rem;
            min-height: 152px;
            margin-bottom: 0.45rem;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            transition: all 0.2s ease;
        }}
        .scada-sc-top {{
            display: flex;
            justify-content: flex-end;
            margin-bottom: 0.35rem;
        }}
        .scada-sc-title {{
            font-size: 0.94rem;
            font-weight: 800;
            margin-bottom: 0.35rem;
            line-height: 1.25;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .scada-sc-desc {{
            font-size: 0.83rem;
            color: #334155;
            line-height: 1.38;
        }}
        .scada-pedagogy-card {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            min-height: 118px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .scada-pedagogy-title {{
            font-size: 0.84rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }}
        .scada-cockpit-card {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            min-height: 138px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .scada-cockpit-label {{
            font-size: 0.81rem;
            font-weight: 700;
            color: {COL_MUTED};
            margin-bottom: 0.4rem;
        }}
        .scada-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.78rem;
            font-weight: 800;
            padding: 0.2rem 0.68rem;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }}
        .scada-pill-active {{
            background-color: {COL_GREEN_BG};
            color: {COL_GREEN};
            border: 1px solid #A7F3D0;
        }}
        .scada-pill-blue {{
            background-color: {COL_BLUE_BG};
            color: {COL_ROYAL};
            border: 1px solid #BFDBFE;
        }}
        .scada-pill-idle {{
            background-color: #F1F5F9;
            color: {COL_MUTED};
            border: 1px solid #CBD5E1;
        }}
        .scada-pill-danger {{
            background-color: {COL_RED_BG};
            color: {COL_RED};
            border: 1px solid #FECACA;
        }}
        .scada-pill-amber {{
            background-color: {COL_AMBER_BG};
            color: {COL_AMBER};
            border: 1px solid #FDE68A;
        }}
        .scada-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }}
        .scada-dot-green {{ background-color: {COL_GREEN}; }}
        .scada-dot-blue {{ background-color: {COL_ROYAL}; }}
        .scada-dot-red {{ background-color: {COL_RED}; }}
        .scada-dot-amber {{ background-color: {COL_AMBER}; }}
        .scada-dot-slate {{ background-color: {COL_MUTED}; }}
        .scada-panel-red {{
            background-color: {COL_CARD};
            border: 2px solid {COL_RED};
            border-top: 6px solid {COL_RED};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.5rem;
            box-shadow: 0 2px 6px rgba(220, 38, 38, 0.08);
        }}
        .scada-panel-green {{
            background-color: {COL_CARD};
            border: 2px solid {COL_GREEN};
            border-top: 6px solid {COL_GREEN};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.5rem;
            box-shadow: 0 2px 6px rgba(5, 150, 105, 0.08);
        }}
        .scada-impact-card {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            min-height: 146px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        }}
        .scada-ai-kpi-card {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-top: 4px solid {COL_BLUE};
            border-radius: 10px;
            padding: 0.95rem 1.0rem;
            min-height: 128px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .scada-info-box {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-left: 5px solid {COL_BLUE};
            border-radius: 8px;
            padding: 0.95rem 1.2rem;
            margin: 0.5rem 0 0.95rem 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .scada-verdict-box {{
            background-color: {COL_GREEN_BG};
            border: 1px solid #A7F3D0;
            border-left: 5px solid {COL_GREEN};
            border-radius: 8px;
            padding: 0.95rem 1.2rem;
            margin: 0.85rem 0;
            color: {COL_SLATE};
        }}
        .scada-layers-wrap {{
            display: flex;
            align-items: stretch;
            justify-content: space-between;
            gap: 0.30rem;
            margin: 0.7rem 0 1.2rem 0;
            flex-wrap: nowrap;
        }}
        .scada-layer-box {{
            flex: 1 1 0%;
            min-width: 0;
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-radius: 10px;
            padding: 0.75rem 0.55rem;
            text-align: center;
        }}
        @media (max-width: 960px) {{
            .scada-layers-wrap {{
                flex-wrap: wrap;
            }}
            .scada-layer-box {{
                flex: 1 1 180px;
            }}
        }}
        .scada-layer-box.highlight {{
            background: linear-gradient(180deg, #EFF6FF 0%, #ECFDF5 100%);
            border: 2.5px solid {COL_GREEN};
            box-shadow: 0 4px 14px rgba(5, 150, 105, 0.14);
        }}
        .scada-flow-wrap {{
            display: flex;
            align-items: stretch;
            justify-content: space-between;
            gap: 0.5rem;
            margin: 0.7rem 0 1.2rem 0;
            flex-wrap: wrap;
        }}
        .scada-flow-card {{
            flex: 1 1 200px;
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-top: 4px solid {COL_BLUE};
            border-radius: 10px;
            padding: 0.95rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .scada-flow-card.protected {{
            border-top-color: {COL_GREEN};
        }}
        .scada-flow-arrow {{
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0 0.15rem;
        }}
        .scada-prio-card {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            min-height: 175px;
            box-shadow: 0 2px 5px rgba(15, 23, 42, 0.05);
        }}
        .scada-glossary-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.6rem;
        }}
        @media (max-width: 900px) {{
            .scada-glossary-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .scada-glossary-item {{
            background-color: {COL_CARD};
            border: 1px solid {COL_BORDER};
            border-top: 3px solid {COL_BLUE};
            border-radius: 8px;
            padding: 0.85rem 1rem;
            font-size: 0.91rem;
            color: #1E293B;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        {flash_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(
    tag: str,
    titre: str,
    explication: str,
    accent_color: str = COL_BLUE,
) -> None:
    """Affiche un en-tête de section sans numérotation avec bandeau explicatif valorisé."""
    st.markdown(
        f"""
        <div class="scada-sec-wrap">
            <div class="scada-sec-top">
                <span class="scada-sec-tag" style="background-color:{accent_color};">{html.escape(tag)}</span>
                <div class="scada-sec-title">{html.escape(titre)}</div>
            </div>
            <div class="scada-sec-explain" style="border-left: 4px solid {accent_color};">
                {html.escape(explication)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_simulator_state() -> SmartGridSimulator:
    """Initialise l'état de simulation et de synchronisation dans st.session_state."""
    if "sim" not in st.session_state:
        artifact = load_model_artifact()
        sim = SmartGridSimulator(model_artifact=artifact, seed=config.RANDOM_SEED)
        for _ in range(5):
            sim.step("S1_Normal")
        st.session_state["sim"] = sim
        st.session_state["history"] = sim.history

    if "scenario" not in st.session_state:
        st.session_state["scenario"] = "S1_Normal"
    if "previous_scenario" not in st.session_state:
        st.session_state["previous_scenario"] = "S1_Normal"
    if "transition_id" not in st.session_state:
        st.session_state["transition_id"] = 0
    if "changed_reflexes" not in st.session_state:
        st.session_state["changed_reflexes"] = set()
    if "flash_active" not in st.session_state:
        st.session_state["flash_active"] = False
    if "auto_play" not in st.session_state:
        st.session_state["auto_play"] = False

    return st.session_state["sim"]


def select_scenario_callback(target_key: str) -> None:
    """Synchronise instantanément le scénario et exécute 3 ticks immédiats."""
    current_key = st.session_state.get("scenario", "S1_Normal")
    sim: SmartGridSimulator = st.session_state["sim"]
    prev_latest = st.session_state["history"][-1]

    st.session_state["previous_scenario"] = current_key
    st.session_state["scenario"] = target_key

    for _ in range(3):
        sim.step(target_key)
    st.session_state["history"] = sim.history
    new_latest = st.session_state["history"][-1]

    changed: set[str] = set()
    if target_key != current_key or new_latest["pred_class"] != prev_latest["pred_class"]:
        changed.add("diag")
    if bool(new_latest["qos_active"]) != bool(prev_latest["qos_active"]) or bool(new_latest["qos_active"]):
        changed.add("qos")
    if bool(new_latest["edge_filter_active"]) != bool(prev_latest["edge_filter_active"]) or bool(new_latest["edge_filter_active"]):
        changed.add("edge")
    if bool(new_latest["failover_active"]) != bool(prev_latest["failover_active"]) or bool(new_latest["failover_active"]):
        changed.add("failover")

    st.session_state["changed_reflexes"] = changed
    st.session_state["transition_id"] = int(st.session_state.get("transition_id", 0)) + 1
    st.session_state["flash_active"] = True


def _cb_step_one() -> None:
    sim: SmartGridSimulator = st.session_state["sim"]
    sim.step(st.session_state["scenario"])
    st.session_state["history"] = sim.history
    st.session_state["flash_active"] = False


def _cb_step_burst() -> None:
    sim: SmartGridSimulator = st.session_state["sim"]
    scenario_key = st.session_state["scenario"]
    for _ in range(15):
        sim.step(scenario_key)
    st.session_state["history"] = sim.history
    st.session_state["flash_active"] = False


def _cb_reset() -> None:
    sim: SmartGridSimulator = st.session_state["sim"]
    sim.reset(seed=config.RANDOM_SEED)
    for _ in range(5):
        sim.step("S1_Normal")
    st.session_state["history"] = sim.history
    st.session_state["previous_scenario"] = st.session_state.get("scenario", "S1_Normal")
    st.session_state["scenario"] = "S1_Normal"
    st.session_state["auto_play"] = False
    st.session_state["top_auto_toggle"] = False
    st.session_state["bottom_auto_toggle"] = False
    st.session_state["changed_reflexes"] = {"diag"}
    st.session_state["transition_id"] = int(st.session_state.get("transition_id", 0)) + 1
    st.session_state["flash_active"] = True


def _cb_sync_auto(source_key: str) -> None:
    val = bool(st.session_state[source_key])
    st.session_state["auto_play"] = val
    other_key = "bottom_auto_toggle" if source_key == "top_auto_toggle" else "top_auto_toggle"
    st.session_state[other_key] = val
    st.session_state["flash_active"] = False


def render_live_network_topology(
    tick_data: dict[str, Any],
    scenario_key: str,
    transition_id: int = 0,
    flash_active: bool = False,
) -> None:
    """Affiche le synoptique SVG/HTML SCADA complet sans aucun chevauchement ni découpage."""
    c1_in = int(tick_data["c1_packets_in"])
    c2_in = int(tick_data["c2_packets_in"])
    c3_in = int(tick_data["c3_packets_in"])
    rate_in = int(tick_data["incoming_rate_pps"])
    snr_db = float(tick_data["snr_db"])

    cl_buf = float(tick_data["classic_buffer_pct"])
    cl_lat = float(tick_data["classic_c1_latency_ms"])
    cl_pdr = float(tick_data["classic_c1_pdr_tick_pct"])
    cl_drop_total = int(tick_data["classic_total_dropped"])
    cl_drop_c1 = int(tick_data["classic_c1_dropped_cumul"])

    ai_buf = float(tick_data["ai_buffer_pct"])
    ai_lat = float(tick_data["ai_c1_latency_ms"])
    ai_pdr = float(tick_data["ai_c1_pdr_tick_pct"])
    ai_inf = float(tick_data["ai_inference_ms"])
    ai_conf = float(tick_data["ai_confidence_pct"])
    pred_cls = int(tick_data["pred_class"])
    pred_label = html.escape(CLASS_LABELS_FULL_FR.get(pred_cls, tick_data["pred_label_fr"]))

    qos_on = bool(tick_data["qos_active"])
    edge_on = bool(tick_data["edge_filter_active"])
    failover_on = bool(tick_data["failover_active"])
    filtered_n = int(tick_data["packets_filtered_edge"])
    bw_saved = float(tick_data["bandwidth_saved_pct"])
    routed_4g = int(tick_data["c1_routed_4g"])
    cost_saved = float(tick_data["mobile_cost_saved_pct"])

    is_dos = (scenario_key == "S4_Attaque_DoS") or (pred_cls == 3)
    is_cong = (scenario_key == "S2_Congestion") or (pred_cls == 1)
    classic_degraded = (cl_lat > config.IEC61850_CRITICAL_LATENCY_MS) or (snr_db < 15.0) or (cl_buf > 70.0)

    if is_dos:
        c3_tag_text = "INONDATION — Attaque par Déni de Service (DoS)"
        c3_tag_bg, c3_tag_fg = COL_RED_BG, COL_RED
        c3_stroke = COL_RED
        c3_flash_cls = "svg-flash-red" if flash_active else ""
    elif is_cong:
        c3_tag_text = f"PIC DE TRAFIC ({rate_in} paquets/s)"
        c3_tag_bg, c3_tag_fg = COL_AMBER_BG, COL_AMBER
        c3_stroke = COL_AMBER
        c3_flash_cls = "svg-flash-amber" if flash_active else ""
    else:
        c3_tag_text = "Trafic domestique nominal"
        c3_tag_bg, c3_tag_fg = "#F1F5F9", COL_MUTED
        c3_stroke = "#CBD5E1"
        c3_flash_cls = ""

    cl_buf_color = COL_RED if cl_buf >= 70.0 else (COL_AMBER if cl_buf >= 40.0 else COL_GREEN)
    cl_buf_width = min(198.0, max(5.0, 1.98 * cl_buf))
    ai_buf_width = min(198.0, max(5.0, 1.98 * ai_buf))

    cl_line_color = COL_RED if classic_degraded else COL_GREEN
    cl_line_cls = "flow-bad" if classic_degraded else "flow-normal"
    cl_cable_note = (
        f"Saturé / Bruité — Signal (SNR) {snr_db:.1f} dB"
        if classic_degraded
        else f"Ligne saine — Signal (SNR) {snr_db:.1f} dB"
    )
    cl_cable_flash = "svg-flash-red" if (flash_active and classic_degraded) else ""

    if cl_lat > config.IEC61850_CRITICAL_LATENCY_MS or cl_pdr < 95.0:
        cl_scada_bg, cl_scada_fg, cl_scada_txt = COL_RED, "#FFFFFF", "ALERTE RETARDÉE (> 50 ms)"
        cl_scada_flash = "svg-flash-red" if flash_active else ""
    else:
        cl_scada_bg, cl_scada_fg, cl_scada_txt = COL_GREEN, "#FFFFFF", "OPÉRATIONNEL (< 50 ms)"
        cl_scada_flash = ""

    if ai_lat <= config.IEC61850_CRITICAL_LATENCY_MS:
        ai_scada_bg, ai_scada_fg, ai_scada_txt = COL_GREEN, "#FFFFFF", "PROTÉGÉ (< 50 ms)"
    else:
        ai_scada_bg, ai_scada_fg, ai_scada_txt = COL_AMBER, "#FFFFFF", "SOUS SURVEILLANCE"

    pred_pill_bg = COL_GREEN_BG if pred_cls == 0 else (COL_RED_BG if pred_cls == 3 else (COL_BLUE_BG if pred_cls == 2 else COL_AMBER_BG))
    pred_pill_fg = COL_GREEN if pred_cls == 0 else (COL_RED if pred_cls == 3 else (COL_ROYAL if pred_cls == 2 else COL_AMBER))

    qos_color = COL_GREEN if qos_on else "#64748B"
    qos_cls = "flow-fast" if qos_on else "flow-normal"
    qos_label = "Voie Prioritaire — Qualité de Service (QoS) : ACTIF" if qos_on else "Qualité de Service (QoS) : EN VEILLE"
    qos_flash = "svg-flash-green" if (flash_active and qos_on) else ""

    edge_color = COL_AMBER if edge_on else "#CBD5E1"
    edge_cls = "flow-amber" if edge_on else "flow-idle"
    edge_label = (
        f"Filtrage Périphérie (Edge) : -{filtered_n} bloqués (-{bw_saved:.1f} %)"
        if edge_on
        else "Filtrage Local en Périphérie (Edge) : EN VEILLE"
    )
    edge_flash = "svg-flash-amber" if (flash_active and edge_on) else ""

    f4g_color = COL_ROYAL if failover_on else "#CBD5E1"
    f4g_cls = "flow-blue" if failover_on else "flow-idle"
    f4g_label = (
        f"Secours 4G/5G : +{routed_4g} alertes (-{cost_saved:.0f} % coût)"
        if failover_on
        else "Secours Sélectif 4G/5G : EN VEILLE"
    )
    f4g_flash = "svg-flash-blue" if (flash_active and failover_on) else ""

    classic_particle_html = (
        """
        <circle r="5" fill="#DC2626">
          <animateMotion dur="2.1s" repeatCount="indefinite" path="M 632 144 L 954 144"/>
        </circle>
        <g>
          <circle cx="792" cy="144" r="10" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.6"/>
          <path d="M 788 140 L 796 148 M 796 140 L 788 148" stroke="#DC2626" stroke-width="2" stroke-linecap="round"/>
          <animate attributeName="opacity" values="1;0.25;1" dur="0.9s" repeatCount="indefinite"/>
        </g>
        """
        if classic_degraded
        else """
        <circle r="4.5" fill="#059669">
          <animateMotion dur="1.3s" repeatCount="indefinite" path="M 632 144 L 954 144"/>
        </circle>
        """
    )

    qos_particle_html = (
        """
        <circle r="5.5" fill="#059669">
          <animateMotion dur="0.85s" repeatCount="indefinite" path="M 632 362 L 954 362"/>
        </circle>
        <circle r="4.5" fill="#34D399">
          <animateMotion dur="0.85s" begin="0.42s" repeatCount="indefinite" path="M 632 362 L 954 362"/>
        </circle>
        """
        if qos_on
        else """
        <circle r="4" fill="#64748B">
          <animateMotion dur="1.6s" repeatCount="indefinite" path="M 632 362 L 954 362"/>
        </circle>
        """
    )

    edge_particle_html = (
        """
        <circle r="4.5" fill="#D97706">
          <animateMotion dur="1.0s" repeatCount="indefinite" path="M 632 454 L 774 454 L 774 474"/>
        </circle>
        """
        if edge_on
        else ""
    )

    f4g_particle_html = (
        """
        <circle r="5.2" fill="#2563EB">
          <animateMotion dur="0.9s" repeatCount="indefinite" path="M 632 548 L 954 548"/>
        </circle>
        <circle r="4.2" fill="#60A5FA">
          <animateMotion dur="0.9s" begin="0.45s" repeatCount="indefinite" path="M 632 548 L 954 548"/>
        </circle>
        """
        if failover_on
        else ""
    )

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; }}
      .wrap {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 14px 8px 14px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      }}
      .topbar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
        padding: 0 4px;
      }}
      .topbar-title {{
        font-size: 13px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: 0.02em;
        text-transform: uppercase;
      }}
      .topbar-sub {{
        font-size: 12px;
        color: #475569;
        font-weight: 700;
      }}
      svg {{
        width: 100%;
        max-height: 594px;
        height: auto;
        display: block;
        margin: 0 auto;
      }}
      @keyframes dashMove {{
        to {{ stroke-dashoffset: -36; }}
      }}
      @keyframes dashSlow {{
        to {{ stroke-dashoffset: -18; }}
      }}
      @keyframes flashRed_{transition_id} {{
        0%, 100% {{ filter: none; stroke-width: 2; }}
        50% {{ filter: drop-shadow(0 0 8px rgba(220, 38, 38, 0.7)); stroke-width: 3.4; }}
      }}
      @keyframes flashGreen_{transition_id} {{
        0%, 100% {{ filter: none; }}
        50% {{ filter: drop-shadow(0 0 8px rgba(5, 150, 105, 0.75)); }}
      }}
      @keyframes flashAmber_{transition_id} {{
        0%, 100% {{ filter: none; }}
        50% {{ filter: drop-shadow(0 0 8px rgba(217, 119, 6, 0.75)); }}
      }}
      @keyframes flashBlue_{transition_id} {{
        0%, 100% {{ filter: none; }}
        50% {{ filter: drop-shadow(0 0 9px rgba(37, 99, 235, 0.8)); }}
      }}
      .svg-flash-red {{ animation: flashRed_{transition_id} 0.7s ease-in-out 4; }}
      .svg-flash-green {{ animation: flashGreen_{transition_id} 0.7s ease-in-out 4; }}
      .svg-flash-amber {{ animation: flashAmber_{transition_id} 0.7s ease-in-out 4; }}
      .svg-flash-blue {{ animation: flashBlue_{transition_id} 0.7s ease-in-out 4; }}
      .flow-fast {{ stroke-dasharray: 10 6; animation: dashMove 0.72s linear infinite; }}
      .flow-normal {{ stroke-dasharray: 8 6; animation: dashMove 1.4s linear infinite; }}
      .flow-amber {{ stroke-dasharray: 9 5; animation: dashMove 0.9s linear infinite; }}
      .flow-blue {{ stroke-dasharray: 10 5; animation: dashMove 0.75s linear infinite; }}
      .flow-bad {{ stroke-dasharray: 6 7; animation: dashSlow 1.9s linear infinite; }}
      .flow-idle {{ stroke-dasharray: 4 6; }}
    </style>
    </head>
    <body>
    <div class="wrap">
      <div class="topbar">
        <span class="topbar-title">Couche de Communication Smart Grid — Flux Identique Dupliqué en Parallèle</span>
        <span class="topbar-sub">Débit total : {rate_in} paquets/s | Rapport Signal sur Bruit (SNR) : {snr_db:.1f} dB</span>
      </div>
      <svg viewBox="0 0 1240 620" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#475569"/>
          </marker>
          <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#DC2626"/>
          </marker>
          <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
          </marker>
          <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#2563EB"/>
          </marker>
          <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#D97706"/>
          </marker>
          <marker id="arr-grey" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#94A3B8"/>
          </marker>
        </defs>

        <!-- COLONNE GAUCHE : 3 SOURCES DU QUARTIER ÉLECTRIQUE -->
        <text x="16" y="22" font-size="11.5" font-weight="800" fill="#475569">SOURCES DU QUARTIER ÉLECTRIQUE</text>

        <!-- Source 1 : Transformateur / Relais IED / PMU -->
        <rect x="16" y="34" width="292" height="162" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
        <rect x="16" y="34" width="6" height="162" rx="3" fill="#DC2626"/>
        <g transform="translate(32, 48)">
          <rect x="0" y="0" width="38" height="38" rx="8" fill="#FEF2F2" stroke="#FECACA"/>
          <path d="M 21 6 L 12 20 H 19 L 17 32 L 26 18 H 19 Z" fill="#DC2626"/>
        </g>
        <text x="80" y="64" font-size="11.2" font-weight="800" fill="#0F172A">Relais Protection Électrique (IED / PMU)</text>
        <text x="80" y="82" font-size="10.5" fill="#475569">Alertes défauts &amp; surtensions</text>
        <text x="32" y="114" font-size="10.5" font-weight="700" fill="#64748B">Norme Temps Réel (&lt; 50 ms — IEC 61850)</text>
        <rect x="32" y="132" width="144" height="32" rx="6" fill="#FEF2F2" stroke="#FECACA"/>
        <text x="104" y="153" text-anchor="middle" font-size="13" font-weight="800" fill="#DC2626">{c1_in} paquets/s</text>

        <!-- Source 2 : Panneau Solaire & Batterie -->
        <rect x="16" y="214" width="292" height="162" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
        <rect x="16" y="214" width="6" height="162" rx="3" fill="#D97706"/>
        <g transform="translate(32, 228)">
          <rect x="0" y="0" width="38" height="38" rx="8" fill="#FFFBEB" stroke="#FDE68A"/>
          <polygon points="7,17 19,17 22,9 10,9" fill="#F59E0B" stroke="#B45309" stroke-width="1"/>
          <line x1="13" y1="9" x2="11" y2="17" stroke="#FFFBEB" stroke-width="1"/>
          <rect x="23" y="14" width="9" height="16" rx="1.5" fill="none" stroke="#B45309" stroke-width="1.5"/>
          <rect x="25" y="11" width="5" height="3" fill="#B45309"/>
          <rect x="25" y="19" width="5" height="9" fill="#D97706"/>
        </g>
        <text x="80" y="244" font-size="12" font-weight="800" fill="#0F172A">Onduleurs Solaires &amp; Batteries</text>
        <text x="80" y="262" font-size="10.5" fill="#475569">Commandes pilotage énergie</text>
        <text x="32" y="294" font-size="10.5" font-weight="700" fill="#64748B">Délai de contrôle toléré (&lt; 200 ms)</text>
        <rect x="32" y="312" width="144" height="32" rx="6" fill="#FFFBEB" stroke="#FDE68A"/>
        <text x="104" y="333" text-anchor="middle" font-size="13" font-weight="800" fill="#D97706">{c2_in} paquets/s</text>

        <!-- Source 3 : Maisons / Compteurs Intelligents -->
        <rect x="16" y="394" width="292" height="196" rx="10" fill="#FFFFFF" stroke="{c3_stroke}" stroke-width="1.8" class="{c3_flash_cls}"/>
        <rect x="16" y="394" width="6" height="196" rx="3" fill="{COL_RED if is_dos else '#475569'}"/>
        <g transform="translate(32, 408)">
          <rect x="0" y="0" width="38" height="38" rx="8" fill="{COL_RED_BG if is_dos else '#F1F5F9'}" stroke="{c3_stroke}"/>
          <polygon points="8,18 17,9 26,18" fill="{COL_RED if is_dos else '#475569'}"/>
          <rect x="10" y="18" width="14" height="12" fill="{COL_RED if is_dos else '#64748B'}"/>
          <rect x="15" y="22" width="4" height="8" fill="#FFFFFF"/>
          <polygon points="22,22 28,16 34,22" fill="{COL_RED if is_dos else '#334155'}"/>
          <rect x="24" y="22" width="8" height="8" fill="{COL_RED if is_dos else '#475569'}"/>
        </g>
        <text x="80" y="424" font-size="12" font-weight="800" fill="#0F172A">Compteurs Intelligents</text>
        <text x="80" y="442" font-size="10.5" fill="#475569">Relevés des foyers (routiniers)</text>
        <rect x="32" y="468" width="136" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1"/>
        <text x="100" y="488" text-anchor="middle" font-size="12.5" font-weight="800" fill="#334155">{c3_in} paquets/s</text>
        <rect x="32" y="514" width="258" height="30" rx="6" fill="{c3_tag_bg}"/>
        <text x="161" y="534" text-anchor="middle" font-size="10.2" font-weight="800" fill="{c3_tag_fg}">{html.escape(c3_tag_text)}</text>

        <!-- BUS DE DUPLICATION DU FLUX -->
        <path d="M 308 115 L 336 115 L 336 492 M 308 295 L 336 295 M 308 492 L 336 492" fill="none" stroke="#64748B" stroke-width="2.4"/>
        <circle cx="336" cy="295" r="6" fill="#1E3A8A"/>
        <path d="M 336 295 L 358 295 L 358 134 L 380 134" fill="none" stroke="#DC2626" stroke-width="2.6" class="flow-normal" marker-end="url(#arr-red)"/>
        <path d="M 336 295 L 358 295 L 358 430 L 380 430" fill="none" stroke="#059669" stroke-width="2.6" class="flow-fast" marker-end="url(#arr-green)"/>

        <!-- VOIE DU HAUT : RÉSEAU CLASSIQUE (ROUGE) -->
        <rect x="384" y="16" width="840" height="236" rx="12" fill="#FEF2F2" stroke="#DC2626" stroke-width="2.2"/>
        <text x="402" y="38" font-size="12" font-weight="800" fill="#DC2626">VOIE CLASSIQUE — File Premier Arrivé, Premier Servi (FIFO)</text>

        <rect x="402" y="52" width="230" height="182" rx="8" fill="#FFFFFF" stroke="#FCA5A5" stroke-width="1.5"/>
        <g transform="translate(414, 62)">
          <rect x="0" y="0" width="32" height="32" rx="6" fill="#FEF2F2" stroke="#FECACA"/>
          <polygon points="6,8 26,8 19,17 19,25 13,25 13,17" fill="#DC2626"/>
        </g>
        <text x="454" y="76" font-size="11.5" font-weight="800" fill="#0F172A">File Unique (FIFO)</text>
        <text x="454" y="92" font-size="10" fill="#64748B">Sans priorité ni filtrage</text>
        <rect x="418" y="108" width="198" height="18" rx="5" fill="#F1F5F9" stroke="#CBD5E1"/>
        <rect x="418" y="108" width="{cl_buf_width:.1f}" height="18" rx="5" fill="{cl_buf_color}"/>
        <text x="517" y="144" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155">Remplissage : {cl_buf:.1f} %</text>
        <rect x="418" y="158" width="198" height="58" rx="6" fill="#FEF2F2" stroke="#FECACA"/>
        <text x="517" y="180" text-anchor="middle" font-size="11.5" font-weight="800" fill="#DC2626">{cl_drop_total} paquets perdus</text>
        <text x="517" y="200" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991B1B">dont {cl_drop_c1} alertes urgentes</text>

        <g class="{cl_cable_flash}">
          <line x1="632" y1="144" x2="954" y2="144" stroke="{cl_line_color}" stroke-width="4.5" class="{cl_line_cls}" marker-end="url(#arr-{'red' if classic_degraded else 'green'})"/>
          {classic_particle_html}
          <rect x="670" y="88" width="246" height="30" rx="6" fill="#FFFFFF" stroke="#E2E8F0"/>
          <path d="M 680 103 H 696 M 684 98 L 692 108" stroke="{cl_line_color}" stroke-width="2" stroke-linecap="round"/>
          <text x="802" y="107" text-anchor="middle" font-size="10.5" font-weight="800" fill="{cl_line_color}">Courants Porteurs en Ligne (CPL)</text>
          <text x="793" y="176" text-anchor="middle" font-size="10.8" font-weight="700" fill="#475569">{html.escape(cl_cable_note)}</text>
        </g>

        <rect x="960" y="52" width="246" height="182" rx="8" fill="#FFFFFF" stroke="#FCA5A5" stroke-width="1.5" class="{cl_scada_flash}"/>
        <g transform="translate(972, 62)">
          <rect x="0" y="0" width="32" height="32" rx="6" fill="#F8FAFC" stroke="#CBD5E1"/>
          <rect x="5" y="7" width="22" height="14" rx="2" fill="#1E293B"/>
          <polyline points="8,15 12,15 14,10 18,18 20,13 24,13" fill="none" stroke="{cl_line_color}" stroke-width="1.8"/>
          <rect x="12" y="23" width="8" height="3" fill="#64748B"/>
        </g>
        <text x="1012" y="76" font-size="10.2" font-weight="800" fill="#0F172A">Centre Supervision Électrique (SCADA)</text>
        <text x="1012" y="92" font-size="10" fill="#64748B">Réception des alertes réseau</text>
        <text x="1083" y="122" text-anchor="middle" font-size="13" font-weight="800" fill="{cl_line_color}">Délai : {cl_lat:.1f} ms</text>
        <text x="1083" y="144" text-anchor="middle" font-size="10.8" font-weight="700" fill="#334155">Taux Livraison (PDR) : {cl_pdr:.1f} %</text>
        <rect x="980" y="168" width="206" height="40" rx="6" fill="{cl_scada_bg}"/>
        <text x="1083" y="192" text-anchor="middle" font-size="11.2" font-weight="800" fill="{cl_scada_fg}">{html.escape(cl_scada_txt)}</text>

        <!-- VOIE DU BAS : PASSERELLE ADAPTATIVE PILOTÉE PAR MODÈLE IA (VERT) -->
        <rect x="384" y="276" width="840" height="322" rx="12" fill="#ECFDF5" stroke="#059669" stroke-width="2.2"/>
        <text x="402" y="298" font-size="12" font-weight="800" fill="#059669">PASSERELLE ADAPTATIVE — Pilotée par Modèle IA</text>

        <rect x="402" y="314" width="230" height="266" rx="8" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1.6"/>
        <g transform="translate(414, 326)">
          <rect x="0" y="0" width="34" height="34" rx="7" fill="#EFF6FF" stroke="#BFDBFE"/>
          <rect x="9" y="9" width="16" height="16" rx="2" fill="#1E3A8A"/>
          <line x1="13" y1="4" x2="13" y2="9" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="21" y1="4" x2="21" y2="9" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="13" y1="25" x2="13" y2="30" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="21" y1="25" x2="21" y2="30" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="4" y1="13" x2="9" y2="13" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="4" y1="21" x2="9" y2="21" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="25" y1="13" x2="30" y2="13" stroke="#1E3A8A" stroke-width="1.8"/>
          <line x1="25" y1="21" x2="30" y2="21" stroke="#1E3A8A" stroke-width="1.8"/>
        </g>
        <text x="456" y="341" font-size="11.8" font-weight="800" fill="#1E3A8A">Sonde &amp; Modèle IA</text>
        <text x="456" y="357" font-size="10.2" font-weight="600" fill="#475569">Classification temps réel</text>
        <rect x="414" y="376" width="206" height="30" rx="6" fill="{pred_pill_bg}"/>
        <text x="517" y="395" text-anchor="middle" font-size="10.2" font-weight="800" fill="{pred_pill_fg}">{pred_label}</text>
        <text x="517" y="428" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Décision : {ai_inf:.2f} ms</text>
        <text x="517" y="448" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Certitude : {ai_conf:.1f} %</text>
        <rect x="418" y="472" width="198" height="18" rx="5" fill="#F1F5F9" stroke="#CBD5E1"/>
        <rect x="418" y="472" width="{ai_buf_width:.1f}" height="18" rx="5" fill="#059669"/>
        <text x="517" y="510" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Remplissage file IA : {ai_buf:.1f} %</text>
        <rect x="418" y="528" width="198" height="34" rx="6" fill="#ECFDF5" stroke="#A7F3D0"/>
        <text x="517" y="549" text-anchor="middle" font-size="10.5" font-weight="800" fill="#059669">3 réflexes pilotés en direct</text>

        <g class="{qos_flash}">
          <path d="M 632 362 L 954 362" fill="none" stroke="{qos_color}" stroke-width="{'4.5' if qos_on else '2.5'}" class="{qos_cls}" marker-end="url(#arr-{'green' if qos_on else 'slate'})"/>
          {qos_particle_html}
          <rect x="650" y="318" width="286" height="28" rx="6" fill="#FFFFFF" stroke="{'#6EE7B7' if qos_on else '#E2E8F0'}" stroke-width="1.4"/>
          <path d="M 660 332 L 666 327 L 666 337 Z M 668 332 L 674 327 L 674 337 Z" fill="{qos_color}"/>
          <text x="802" y="336" text-anchor="middle" font-size="10.0" font-weight="800" fill="{qos_color}">{html.escape(qos_label)}</text>
        </g>

        <g class="{edge_flash}">
          <path d="M 632 454 L 774 454 L 774 476" fill="none" stroke="{edge_color}" stroke-width="{'3.5' if edge_on else '2.0'}" class="{edge_cls}" marker-end="url(#arr-{'amber' if edge_on else 'grey'})"/>
          {edge_particle_html}
          <rect x="650" y="410" width="286" height="28" rx="6" fill="#FFFFFF" stroke="{'#FCD34D' if edge_on else '#E2E8F0'}" stroke-width="1.4"/>
          <polygon points="660,418 674,418 669,425 669,431 665,431 665,425" fill="{COL_AMBER if edge_on else '#94A3B8'}"/>
          <text x="802" y="428" text-anchor="middle" font-size="10" font-weight="800" fill="{COL_AMBER if edge_on else '#64748B'}">{html.escape(edge_label)}</text>
        </g>

        <g class="{f4g_flash}">
          <path d="M 632 548 L 954 548" fill="none" stroke="{f4g_color}" stroke-width="{'4.2' if failover_on else '2.0'}" class="{f4g_cls}" marker-end="url(#arr-{'blue' if failover_on else 'grey'})"/>
          {f4g_particle_html}
          <rect x="650" y="504" width="286" height="28" rx="6" fill="#FFFFFF" stroke="{'#93C5FD' if failover_on else '#E2E8F0'}" stroke-width="1.4"/>
          <g transform="translate(658, 509)">
            <line x1="9" y1="6" x2="9" y2="18" stroke="{COL_ROYAL if failover_on else '#94A3B8'}" stroke-width="1.8"/>
            <circle cx="9" cy="5" r="2" fill="{COL_ROYAL if failover_on else '#94A3B8'}"/>
            <path d="M 4 3 A 7 7 0 0 0 4 11 M 14 3 A 7 7 0 0 1 14 11" fill="none" stroke="{COL_ROYAL if failover_on else '#94A3B8'}" stroke-width="1.4"/>
          </g>
          <text x="804" y="522" text-anchor="middle" font-size="10.2" font-weight="800" fill="{COL_ROYAL if failover_on else '#64748B'}">{html.escape(f4g_label)}</text>
        </g>

        <rect x="960" y="314" width="246" height="266" rx="8" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1.6"/>
        <g transform="translate(972, 326)">
          <rect x="0" y="0" width="34" height="34" rx="7" fill="#ECFDF5" stroke="#A7F3D0"/>
          <path d="M 17 5 L 27 9 V 17 C 27 23 22 28 17 30 C 12 28 7 23 7 17 V 9 Z" fill="#059669"/>
          <polyline points="12,17 16,21 23,13" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <text x="1014" y="341" font-size="10.2" font-weight="800" fill="#0F172A">Centre Supervision Électrique (SCADA)</text>
        <text x="1014" y="357" font-size="10.2" font-weight="700" fill="#059669">Réception protégée en direct</text>
        <text x="1083" y="398" text-anchor="middle" font-size="15" font-weight="800" fill="#059669">Délai : {ai_lat:.1f} ms</text>
        <text x="1083" y="424" text-anchor="middle" font-size="11.2" font-weight="700" fill="#334155">Taux Livraison (PDR) : {ai_pdr:.1f} %</text>
        <text x="1083" y="454" text-anchor="middle" font-size="10.2" font-weight="700" fill="#475569">Norme Temps Réel</text>
        <text x="1083" y="470" text-anchor="middle" font-size="10.2" font-weight="700" fill="#475569">(&lt; 50 ms — IEC 61850)</text>
        <rect x="980" y="514" width="206" height="44" rx="6" fill="{ai_scada_bg}"/>
        <text x="1083" y="541" text-anchor="middle" font-size="12" font-weight="800" fill="{ai_scada_fg}">{html.escape(ai_scada_txt)}</text>
      </svg>
    </div>
    </body>
    </html>
    """
    components.html(html_doc, height=660, scrolling=False)


def _render_scenario_cards_and_controls(prefix: str, compact: bool = False) -> None:
    """Affiche les 4 cases colorées S1-S4 et les 4 commandes synchronisées."""
    active_key = st.session_state["scenario"]
    cols = st.columns(4)

    for col, spec in zip(cols, SCENARIO_SPECS):
        sc_key = spec["key"]
        is_active = sc_key == active_key
        with col:
            if not compact:
                border_css = f"3px solid {spec['color']}" if is_active else f"1px solid {COL_BORDER}"
                bg_css = spec["bg"] if is_active else COL_CARD
                shadow_css = "0 4px 12px rgba(15, 23, 42, 0.10)" if is_active else "0 1px 2px rgba(15, 23, 42, 0.04)"
                badge_html = (
                    f'<span style="background:{spec["color"]};color:#FFFFFF;'
                    f'font-size:0.70rem;font-weight:800;padding:0.15rem 0.55rem;border-radius:999px;">ACTIF</span>'
                    if is_active
                    else f'<span style="background:#F1F5F9;color:{COL_MUTED};'
                    f'font-size:0.70rem;font-weight:700;padding:0.15rem 0.55rem;border-radius:999px;">INACTIF</span>'
                )
                st.markdown(
                    f"""
                    <div class="scada-sc-card" style="background:{bg_css};border:{border_css};box-shadow:{shadow_css};">
                        <div class="scada-sc-top">{badge_html}</div>
                        <div class="scada-sc-title" style="color:{spec['color'] if is_active else COL_SLATE};">{html.escape(spec['title'])}</div>
                        <div class="scada-sc-desc">{html.escape(spec['desc'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                btn_label = f"Actif : {spec['short_btn']}" if is_active else f"Activer {spec['short_btn']}"
            else:
                btn_label = f"ACTIF — {spec['short_btn']}" if is_active else spec["short_btn"]

            st.button(
                btn_label,
                key=f"{prefix}_sc_{sc_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=select_scenario_callback,
                args=(sc_key,),
            )

    c1, c2, c3, c4 = st.columns([1.3, 1.35, 1.35, 1.0])
    with c1:
        st.button(
            "Avancer pas à pas (+1 s)",
            key=f"{prefix}_btn_step",
            width="stretch",
            type="primary",
            on_click=_cb_step_one,
        )
    with c2:
        st.button(
            "Simuler une rafale (+15 s)",
            key=f"{prefix}_btn_burst",
            width="stretch",
            type="primary",
            on_click=_cb_step_burst,
        )
    with c3:
        st.toggle(
            "Lecture Continue (Auto)",
            value=bool(st.session_state.get("auto_play", False)),
            key=f"{prefix}_auto_toggle",
            on_change=_cb_sync_auto,
            args=(f"{prefix}_auto_toggle",),
        )
    with c4:
        st.button(
            "Réinitialiser",
            key=f"{prefix}_btn_reset",
            width="stretch",
            on_click=_cb_reset,
        )


def _build_latency_gauge(
    value_ms: float,
    title: str,
    bar_color: str,
    reference_ms: float | None = None,
) -> go.Figure:
    """Construit une jauge compteur de vitesse Plotly (0 à 300 ms)."""
    mode = "gauge+number+delta" if reference_ms is not None else "gauge+number"
    indicator_kwargs: dict[str, Any] = {
        "mode": mode,
        "value": float(value_ms),
        "number": {"suffix": " ms", "valueformat": ".1f", "font": {"size": 28, "color": COL_SLATE}},
        "title": {"text": title, "font": {"size": 14, "color": COL_SLATE}},
        "gauge": {
            "axis": {"range": [0, 300], "tickwidth": 1, "tickcolor": COL_MUTED},
            "bar": {"color": bar_color, "thickness": 0.34},
            "bgcolor": "#FFFFFF",
            "borderwidth": 1,
            "bordercolor": COL_BORDER,
            "steps": [
                {"range": [0, 50], "color": COL_GREEN_BG},
                {"range": [50, 300], "color": COL_RED_BG},
            ],
            "threshold": {
                "line": {"color": COL_RED, "width": 3},
                "thickness": 0.85,
                "value": config.IEC61850_CRITICAL_LATENCY_MS,
            },
        },
    }
    if reference_ms is not None:
        indicator_kwargs["delta"] = {
            "reference": float(reference_ms),
            "valueformat": ".1f",
            "suffix": " ms",
            "decreasing": {"color": COL_GREEN},
            "increasing": {"color": COL_RED},
        }

    fig = go.Figure(go.Indicator(**indicator_kwargs))
    fig.update_layout(
        paper_bgcolor="white",
        margin=dict(l=22, r=22, t=46, b=10),
        height=230,
    )
    return fig


def _build_donut_chart(pct_value: float, title: str, fill_color: str) -> go.Figure:
    """Construit un cercle de pourcentage (Donut Plotly) propre et lisible."""
    val = float(max(0.0, min(100.0, pct_value)))
    fig = go.Figure(
        go.Pie(
            values=[val, max(0.0, 100.0 - val)],
            labels=["Mesuré", "Reste"],
            hole=0.68,
            marker_colors=[fill_color, "#E2E8F0"],
            textinfo="none",
            hoverinfo="skip",
            sort=False,
            direction="clockwise",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=12.0, color=COL_SLATE)),
        showlegend=False,
        paper_bgcolor="white",
        margin=dict(l=12, r=12, t=54, b=8),
        height=210,
        annotations=[
            dict(
                text=f"<b>{val:.1f} %</b>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color=fill_color),
                showarrow=False,
            )
        ],
    )
    return fig


def _build_latency_live_chart(df_hist: pd.DataFrame) -> go.Figure:
    """Courbe temps réel : Évolution de la latence des alertes urgentes (ms)."""
    fig = go.Figure()
    max_y = max(float(df_hist["classic_c1_latency_ms"].max()), 90.0) * 1.15

    fig.add_hrect(
        y0=config.IEC61850_CRITICAL_LATENCY_MS,
        y1=max_y,
        fillcolor="rgba(220, 38, 38, 0.08)",
        line_width=0,
        annotation_text="Zone Critique (&gt; 50 ms)",
        annotation_position="top right",
        annotation_font_color=COL_RED,
    )
    fig.add_hline(
        y=config.IEC61850_CRITICAL_LATENCY_MS,
        line_dash="dash",
        line_color=COL_RED,
        line_width=2,
        annotation_text="Norme (&lt; 50 ms — IEC 61850)",
        annotation_position="bottom right",
        annotation_font_color=COL_RED,
    )

    fig.add_trace(
        go.Scatter(
            x=df_hist["tick"],
            y=df_hist["classic_c1_latency_ms"],
            mode="lines+markers",
            name="Réseau Classique (FIFO)",
            line=dict(color=COL_RED, width=2.8, dash="dot"),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["tick"],
            y=df_hist["ai_c1_latency_ms"],
            mode="lines+markers",
            name="Passerelle Modèle IA",
            line=dict(color=COL_GREEN, width=3.2),
            marker=dict(size=5),
        )
    )
    fig.update_layout(
        title=dict(text="Évolution de la Latence des Alertes (ms)", font=dict(size=14, color=COL_SLATE)),
        xaxis_title="Temps simulé (secondes)",
        yaxis_title="Latence des alertes (ms)",
        yaxis_range=[0, max_y],
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=52, r=28, t=50, b=76),
        height=360,
    )
    return fig


def _build_pdr_live_chart(df_hist: pd.DataFrame) -> go.Figure:
    """Courbe temps réel : Fiabilité de livraison des alertes (PDR %)."""
    fig = go.Figure()
    fig.add_hline(
        y=99.0,
        line_dash="dash",
        line_color=COL_GREEN,
        line_width=1.8,
        annotation_text="Cible : 99 %",
        annotation_position="bottom right",
        annotation_font_color=COL_GREEN,
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["tick"],
            y=df_hist["classic_c1_pdr_tick_pct"],
            mode="lines+markers",
            name="Réseau Classique (FIFO)",
            line=dict(color=COL_RED, width=2.8, dash="dot"),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["tick"],
            y=df_hist["ai_c1_pdr_tick_pct"],
            mode="lines+markers",
            name="Passerelle Modèle IA",
            line=dict(color=COL_GREEN, width=3.2),
            marker=dict(size=5),
        )
    )
    fig.update_layout(
        title=dict(text="Taux de Livraison des Alertes (PDR %)", font=dict(size=14, color=COL_SLATE)),
        xaxis_title="Temps simulé (secondes)",
        yaxis_title="Taux de Livraison (PDR %)",
        yaxis_range=[0, 108],
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=52, r=28, t=50, b=76),
        height=360,
    )
    return fig


def render_tab_live_demo(sim: SmartGridSimulator) -> None:
    """Onglet 1 : Démo Interactive : Avant / Après."""
    scenario_key = st.session_state["scenario"]
    transition_id = int(st.session_state.get("transition_id", 0))
    flash_active = bool(st.session_state.get("flash_active", False))
    changed_reflexes = set(st.session_state.get("changed_reflexes", set()))
    flash_cls = f"scada-flash-card-{transition_id}" if flash_active else ""

    render_section_header(
        "BLOC",
        "Choix du Scénario & Pilotage en Direct",
        "Cliquez sur une des 4 situations réseau pour déclencher la crise et observer instantanément la réaction du réseau classique et de notre passerelle.",
        accent_color=COL_BLUE,
    )
    _render_scenario_cards_and_controls(prefix="top", compact=False)

    render_section_header(
        "BLOC",
        "Comprendre la Situation en Cours",
        "Résumé immédiat en 3 points : l'événement sur la ligne électrique, pourquoi le réseau classique échoue et comment notre Modèle IA protège le trafic.",
        accent_color=COL_SLATE,
    )
    ped = SCENARIO_PEDAGOGY[scenario_key]
    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        st.markdown(
            f"""
            <div class="scada-pedagogy-card" style="border-top: 4px solid {COL_SLATE};">
                <div class="scada-pedagogy-title" style="color:{COL_SLATE};">Ce qui se passe sur le réseau</div>
                <div style="font-size:0.91rem;color:#334155;">{ped['what']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_col2:
        st.markdown(
            f"""
            <div class="scada-pedagogy-card" style="border-top: 4px solid {COL_RED};">
                <div class="scada-pedagogy-title" style="color:{COL_RED};">Pourquoi le réseau classique échoue</div>
                <div style="font-size:0.91rem;color:#334155;">{ped['classic']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_col3:
        st.markdown(
            f"""
            <div class="scada-pedagogy-card" style="border-top: 4px solid {COL_GREEN};">
                <div class="scada-pedagogy-title" style="color:{COL_GREEN};">Comment le Modèle IA réagit</div>
                <div style="font-size:0.91rem;color:#334155;">{ped['ai']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    history = st.session_state["history"]
    latest = history[-1]
    df_hist = pd.DataFrame(history[-60:])

    render_section_header(
        "SECTION",
        "Simulation Visuelle de la Couche de Communication",
        "Le même flux de messages électriques traverse en parallèle la voie classique (en haut, rouge) et notre passerelle pilotée par Modèle IA (en bas, vert).",
        accent_color=COL_GREEN,
    )
    render_live_network_topology(latest, scenario_key, transition_id=transition_id, flash_active=flash_active)

    render_section_header(
        "SECTION",
        "Diagnostic du Modèle IA & Réflexes Activés",
        "Le Modèle IA identifie l'état du réseau en moins d'une milliseconde et active uniquement les mécanismes de protection nécessaires.",
        accent_color=COL_BLUE,
    )
    c_diag, c_qos, c_edge, c_4g = st.columns(4)
    pred_cls = int(latest["pred_class"])
    pred_full = CLASS_LABELS_FULL_FR.get(pred_cls, latest["pred_label_fr"])
    if pred_cls == 0:
        diag_color, diag_bg = COL_GREEN, COL_GREEN_BG
        diag_pill = f'<span class="scada-pill scada-pill-active"><span class="scada-dot scada-dot-green"></span>{pred_full}</span>'
    elif pred_cls == 3:
        diag_color, diag_bg = COL_RED, COL_RED_BG
        diag_pill = f'<span class="scada-pill scada-pill-danger"><span class="scada-dot scada-dot-red"></span>{pred_full}</span>'
    elif pred_cls == 2:
        diag_color, diag_bg = COL_ROYAL, COL_BLUE_BG
        diag_pill = f'<span class="scada-pill scada-pill-blue"><span class="scada-dot scada-dot-blue"></span>{pred_full}</span>'
    else:
        diag_color, diag_bg = COL_AMBER, COL_AMBER_BG
        diag_pill = f'<span class="scada-pill scada-pill-amber"><span class="scada-dot scada-dot-amber"></span>{pred_full}</span>'

    diag_flash = flash_cls if "diag" in changed_reflexes else ""
    with c_diag:
        st.markdown(
            f"""
            <div class="scada-cockpit-card {diag_flash}" style="background:{diag_bg};border:2px solid {diag_color};">
                <div class="scada-cockpit-label" style="color:{diag_color};">Diagnostic Modèle IA (t = {latest['tick']} s)</div>
                <div style="margin-bottom:0.45rem;">{diag_pill}</div>
                <div style="font-size:0.86rem;color:#1E293B;font-weight:700;">
                    Certitude : {latest['ai_confidence_pct']:.1f} % | Décision : {latest['ai_inference_ms']:.2f} ms
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    qos_active = bool(latest["qos_active"])
    qos_flash = flash_cls if (qos_active and "qos" in changed_reflexes) else ""
    qos_card_style = (
        f"background:{COL_GREEN_BG};border:2px solid {COL_GREEN};"
        if qos_active
        else f"background:{COL_CARD};border:1px solid {COL_BORDER};"
    )
    qos_pill = (
        '<span class="scada-pill scada-pill-active"><span class="scada-dot scada-dot-green"></span>ACTIF</span>'
        if qos_active
        else '<span class="scada-pill scada-pill-idle"><span class="scada-dot scada-dot-slate"></span>EN VEILLE</span>'
    )
    qos_desc = (
        "Les alertes électriques urgentes doublent toute la file d'attente pour arriver sous 50 ms."
        if qos_active
        else "Trafic fluide : aucune réorganisation de file nécessaire."
    )
    with c_qos:
        st.markdown(
            f"""
            <div class="scada-cockpit-card {qos_flash}" style="{qos_card_style}">
                <div class="scada-cockpit-label">Réflexe 1 : Voie Prioritaire — Qualité de Service (QoS)</div>
                <div style="margin-bottom:0.4rem;">{qos_pill}</div>
                <div style="font-size:0.84rem;color:#334155;">{qos_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    edge_active = bool(latest["edge_filter_active"])
    edge_flash = flash_cls if (edge_active and "edge" in changed_reflexes) else ""
    edge_card_style = (
        f"background:{COL_GREEN_BG};border:2px solid {COL_GREEN};"
        if edge_active
        else f"background:{COL_CARD};border:1px solid {COL_BORDER};"
    )
    edge_pill = (
        '<span class="scada-pill scada-pill-active"><span class="scada-dot scada-dot-green"></span>ACTIF</span>'
        if edge_active
        else '<span class="scada-pill scada-pill-idle"><span class="scada-dot scada-dot-slate"></span>EN VEILLE</span>'
    )
    edge_desc = (
        f"Bloque {latest['packets_filtered_edge']} relevés compteurs redondants (-{latest['bandwidth_saved_pct']:.1f} % de trafic inutile)."
        if edge_active
        else "Ligne non saturée : tous les relevés compteurs passent normalement."
    )
    with c_edge:
        st.markdown(
            f"""
            <div class="scada-cockpit-card {edge_flash}" style="{edge_card_style}">
                <div class="scada-cockpit-label">Réflexe 2 : Filtrage Local en Périphérie (Edge)</div>
                <div style="margin-bottom:0.4rem;">{edge_pill}</div>
                <div style="font-size:0.84rem;color:#334155;">{edge_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    failover_active = bool(latest["failover_active"])
    f4g_flash = flash_cls if (failover_active and "failover" in changed_reflexes) else ""
    f4g_card_style = (
        f"background:{COL_BLUE_BG};border:2px solid {COL_ROYAL};"
        if failover_active
        else f"background:{COL_CARD};border:1px solid {COL_BORDER};"
    )
    f4g_pill = (
        '<span class="scada-pill scada-pill-blue"><span class="scada-dot scada-dot-blue"></span>ACTIF</span>'
        if failover_active
        else '<span class="scada-pill scada-pill-idle"><span class="scada-dot scada-dot-slate"></span>EN VEILLE</span>'
    )
    f4g_desc = (
        f"Ligne principale dégradée : {latest['c1_routed_4g']} alertes vitales déviées sur 4G/5G (-{latest['mobile_cost_saved_pct']:.0f} % de coût vs bascule totale)."
        if failover_active
        else "Ligne principale fiable : 0 € dépensé sur le réseau mobile 4G/5G."
    )
    with c_4g:
        st.markdown(
            f"""
            <div class="scada-cockpit-card {f4g_flash}" style="{f4g_card_style}">
                <div class="scada-cockpit-label">Réflexe 3 : Secours Sélectif 4G/5G</div>
                <div style="margin-bottom:0.4rem;">{f4g_pill}</div>
                <div style="font-size:0.84rem;color:#334155;">{f4g_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header(
        "SECTION",
        "Comparaison Chiffrée : Classique vs Modèle IA",
        "Observez l'écart direct entre les deux systèmes : nos alertes urgentes doivent impérativement rester dans la zone verte sous 50 millisecondes.",
        accent_color=COL_SLATE,
    )
    col_classic, col_ai = st.columns(2)

    cl_lat = float(latest["classic_c1_latency_ms"])
    cl_pdr = float(latest["classic_c1_pdr_tick_pct"])
    cl_buf = float(latest["classic_buffer_pct"])
    ai_lat = float(latest["ai_c1_latency_ms"])
    ai_pdr = float(latest["ai_c1_pdr_tick_pct"])
    ai_buf = float(latest["ai_buffer_pct"])

    with col_classic:
        st.markdown(
            f"""
            <div class="scada-panel-red">
                <div style="font-size:1.05rem;font-weight:800;color:{COL_RED};">
                    Réseau Classique — File Premier Arrivé, Premier Servi (FIFO)
                </div>
                <div style="font-size:0.85rem;color:{COL_MUTED};">
                    Aucune distinction entre une alerte critique et un relevé de compteur ordinaire
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cl_gauge_color = COL_RED if cl_lat > config.IEC61850_CRITICAL_LATENCY_MS else COL_GREEN
        st.plotly_chart(
            _build_latency_gauge(cl_lat, "Latence des Alertes Urgentes (ms)", cl_gauge_color),
            width="stretch",
        )
        d_cl, m_cl = st.columns([1.1, 1.0])
        with d_cl:
            st.plotly_chart(
                _build_donut_chart(
                    cl_pdr,
                    "Taux de Livraison des Alertes (PDR)",
                    COL_RED if cl_pdr < 95.0 else COL_MUTED,
                ),
                width="stretch",
            )
        with m_cl:
            st.metric("Alertes perdues (cumul)", f"{int(latest['classic_c1_dropped_cumul'])}")
            st.metric("Remplissage file", f"{cl_buf:.1f} %")
            st.progress(min(100, max(0, int(round(cl_buf)))) / 100.0)

    with col_ai:
        st.markdown(
            f"""
            <div class="scada-panel-green">
                <div style="font-size:1.05rem;font-weight:800;color:{COL_GREEN};">
                    Notre Passerelle Adaptative — Pilotée par Modèle IA
                </div>
                <div style="font-size:0.85rem;color:{COL_MUTED};">
                    Qualité de Service (QoS) + Filtrage Local en Périphérie (Edge) + Secours 4G/5G Sélectif
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ai_gauge_color = COL_GREEN if ai_lat <= config.IEC61850_CRITICAL_LATENCY_MS else COL_AMBER
        st.plotly_chart(
            _build_latency_gauge(
                ai_lat,
                "Latence des Alertes Urgentes (ms)",
                ai_gauge_color,
                reference_ms=cl_lat,
            ),
            width="stretch",
        )
        d_ai1, d_ai2 = st.columns(2)
        with d_ai1:
            st.plotly_chart(
                _build_donut_chart(ai_pdr, "Taux de Livraison des Alertes (PDR)", COL_GREEN),
                width="stretch",
            )
        with d_ai2:
            if scenario_key == "S3_Degradation_Lien" or (failover_active and not edge_active):
                st.plotly_chart(
                    _build_donut_chart(
                        float(latest["mobile_cost_saved_pct"]),
                        "Coût 4G/5G Économisé (%)",
                        COL_BLUE,
                    ),
                    width="stretch",
                )
            else:
                st.plotly_chart(
                    _build_donut_chart(
                        float(latest["bandwidth_saved_pct"]),
                        "Trafic Inutile Éliminé (%)",
                        COL_GREEN,
                    ),
                    width="stretch",
                )

        b_ai1, b_ai2 = st.columns(2)
        with b_ai1:
            st.metric("Remplissage file d'attente", f"{ai_buf:.1f} %")
            st.progress(min(100, max(0, int(round(ai_buf)))) / 100.0)
        with b_ai2:
            speed_gain = cl_lat / max(ai_lat, 0.1)
            st.metric("Gain de vitesse", f"{speed_gain:.1f}x plus rapide")

    render_section_header(
        "SECTION",
        "Pilotage Rapide & Courbes d'Évolution",
        "Changez de scénario directement ici sans remonter pour comparer en continu la latence et la fiabilité des alertes urgentes.",
        accent_color=COL_ROYAL,
    )
    _render_scenario_cards_and_controls(prefix="bottom", compact=True)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(_build_latency_live_chart(df_hist), width="stretch")
    with g2:
        st.plotly_chart(_build_pdr_live_chart(df_hist), width="stretch")

    if st.session_state.get("auto_play"):
        time.sleep(0.8)
        st.session_state["flash_active"] = False
        sim.step(st.session_state["scenario"])
        st.session_state["history"] = sim.history
        st.rerun()


def render_tab_comparison() -> None:
    """Onglet 2 : Bilan Comparatif (Scénarios S1 à S4)."""
    if st.button("Relancer le Benchmark Complet (400 secondes simulées)", type="primary"):
        with st.spinner("Exécution des 400 secondes de comparaison en cours..."):
            updated_df = run_full_benchmark(ticks_per_scenario=100, seed=config.RANDOM_SEED)
            generate_executive_chart(updated_df)
        load_scenario_report.clear()
        st.rerun()

    report_df = load_scenario_report().copy()
    report_df["full_label"] = report_df["scenario_key"].map(SCENARIO_KEY_TO_FULL_FR)
    crises = report_df[report_df["scenario_key"] != "S1_Normal"]

    avg_lat_red = float(crises["latency_reduction_pct"].mean())
    avg_cl_lat = float(crises["classic_c1_latency_ms"].mean())
    avg_ai_lat = float(crises["ai_c1_latency_ms"].mean())
    speedup_x = avg_cl_lat / max(avg_ai_lat, 0.1)
    avg_ai_pdr = float(crises["ai_c1_pdr_pct"].mean())
    avg_cl_pdr = float(crises["classic_c1_pdr_pct"].mean())
    bw_crises = report_df[report_df["scenario_key"].isin(["S2_Congestion", "S4_Attaque_DoS"])]
    avg_bw_saved = float(bw_crises["bandwidth_saved_pct"].mean())
    s3_cost_saved = float(
        report_df.loc[report_df["scenario_key"] == "S3_Degradation_Lien", "mobile_cost_saved_pct"].iloc[0]
    )

    render_section_header(
        "SECTION",
        "Synthèse des Gains en Situation de Crise",
        "Moyenne réelle mesurée sur les 3 crises (Congestion, Bruit CPL et Attaque DoS) : vitesse gagnée, alertes sauvées et économies réseau.",
        accent_color=COL_GREEN,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="scada-impact-card" style="border-top: 5px solid {COL_GREEN};">
                <div style="font-size:0.86rem;color:{COL_MUTED};font-weight:700;text-transform:uppercase;">Vitesse sur Alertes Urgentes</div>
                <div style="font-size:2.25rem;font-weight:800;color:{COL_GREEN};margin:0.25rem 0;">-{avg_lat_red:.1f} % de délai</div>
                <div style="font-size:0.94rem;font-weight:700;color:{COL_SLATE};">Alertes {speedup_x:.1f}x plus rapides en crise</div>
                <div style="font-size:0.83rem;color:{COL_MUTED};margin-top:0.2rem;">Moyenne {avg_ai_lat:.1f} ms contre {avg_cl_lat:.1f} ms en classique</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="scada-impact-card" style="border-top: 5px solid {COL_GREEN};">
                <div style="font-size:0.86rem;color:{COL_MUTED};font-weight:700;text-transform:uppercase;">Fiabilité des Alertes Vitales</div>
                <div style="font-size:2.25rem;font-weight:800;color:{COL_GREEN};margin:0.25rem 0;">{avg_ai_pdr:.1f} % livrées</div>
                <div style="font-size:0.94rem;font-weight:700;color:{COL_SLATE};">Quasi zéro perte d'alerte critique</div>
                <div style="font-size:0.83rem;color:{COL_MUTED};margin-top:0.2rem;">Contre seulement {avg_cl_pdr:.1f} % en réseau classique sans adaptation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="scada-impact-card" style="border-top: 5px solid {COL_BLUE};">
                <div style="font-size:0.86rem;color:{COL_MUTED};font-weight:700;text-transform:uppercase;">Économies Réseau &amp; Mobile</div>
                <div style="font-size:1.70rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">-{avg_bw_saved:.1f} % trafic | -{s3_cost_saved:.1f} % 4G</div>
                <div style="font-size:0.94rem;font-weight:700;color:{COL_BLUE};">Moins de trafic inutile et 4G maîtrisée</div>
                <div style="font-size:0.83rem;color:{COL_MUTED};margin-top:0.2rem;">Filtrage Local (Edge) en surcharge et 4G/5G sélective en panne CPL</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header(
        "SECTION",
        "Comparaison Visuelle Scénario par Scénario",
        "En rouge, le réseau classique sans adaptation ; en vert, notre passerelle pilotée par Modèle IA sur les mêmes 400 secondes simulées.",
        accent_color=COL_BLUE,
    )

    full_labels = [
        "S1 : Fonctionnement<br>Normal",
        "S2 : Congestion<br>(Pic de Trafic)",
        "S3 : Dégradation<br>(Bruit CPL)",
        "S4 : Attaque par Déni<br>de Service (DoS)",
    ]
    b1, b2 = st.columns(2)
    with b1:
        fig_lat = go.Figure()
        fig_lat.add_trace(
            go.Bar(
                name="Réseau Classique — File Premier Arrivé, Premier Servi (FIFO)",
                x=full_labels,
                y=report_df["classic_c1_latency_ms"],
                marker_color=COL_RED,
                text=report_df["classic_c1_latency_ms"].round(1),
                textposition="outside",
            )
        )
        fig_lat.add_trace(
            go.Bar(
                name="Passerelle Adaptative — Modèle IA",
                x=full_labels,
                y=report_df["ai_c1_latency_ms"],
                marker_color=COL_GREEN,
                text=report_df["ai_c1_latency_ms"].round(1),
                textposition="outside",
            )
        )
        fig_lat.add_hline(
            y=config.IEC61850_CRITICAL_LATENCY_MS,
            line_dash="dash",
            line_color=COL_RED,
            line_width=2,
        )
        fig_lat.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name="Norme (< 50 ms — IEC 61850)",
                line=dict(color=COL_RED, dash="dash", width=2),
            )
        )
        fig_lat.update_layout(
            barmode="group",
            title=dict(text="Latence Moyenne des Alertes Critiques (ms)", font=dict(size=14, color=COL_SLATE)),
            yaxis_title="Latence (ms)",
            yaxis_range=[0, float(report_df["classic_c1_latency_ms"].max()) * 1.25],
            xaxis=dict(tickangle=0),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
            margin=dict(l=52, r=20, t=54, b=110),
            height=420,
        )
        st.plotly_chart(fig_lat, width="stretch")

    with b2:
        fig_pdr = go.Figure()
        fig_pdr.add_trace(
            go.Bar(
                name="Réseau Classique — File Premier Arrivé, Premier Servi (FIFO)",
                x=full_labels,
                y=report_df["classic_c1_pdr_pct"],
                marker_color=COL_RED,
                text=report_df["classic_c1_pdr_pct"].round(1).astype(str) + " %",
                textposition="outside",
            )
        )
        fig_pdr.add_trace(
            go.Bar(
                name="Passerelle Adaptative — Modèle IA",
                x=full_labels,
                y=report_df["ai_c1_pdr_pct"],
                marker_color=COL_GREEN,
                text=report_df["ai_c1_pdr_pct"].round(1).astype(str) + " %",
                textposition="outside",
            )
        )
        fig_pdr.update_layout(
            barmode="group",
            title=dict(text="Fiabilité — Taux de Livraison des Alertes (PDR %)", font=dict(size=14, color=COL_SLATE)),
            yaxis_title="Taux de Livraison (%)",
            yaxis_range=[0, 118],
            xaxis=dict(tickangle=0),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
            margin=dict(l=52, r=20, t=54, b=110),
            height=420,
        )
        st.plotly_chart(fig_pdr, width="stretch")

    s2_bw = float(report_df.loc[report_df["scenario_key"] == "S2_Congestion", "bandwidth_saved_pct"].iloc[0])
    s4_bw = float(report_df.loc[report_df["scenario_key"] == "S4_Attaque_DoS", "bandwidth_saved_pct"].iloc[0])
    d1, d2, d3 = st.columns(3)
    with d1:
        st.plotly_chart(
            _build_donut_chart(
                s2_bw,
                "Trafic Bloqué en Périphérie<br>(Edge — Congestion S2)",
                COL_GREEN,
            ),
            width="stretch",
        )
    with d2:
        st.plotly_chart(
            _build_donut_chart(
                s4_bw,
                "Faux Trafic Bloqué en Périphérie<br>(Edge — Attaque DoS S4)",
                COL_GREEN,
            ),
            width="stretch",
        )
    with d3:
        st.plotly_chart(
            _build_donut_chart(
                s3_cost_saved,
                "Coût Mobile 4G/5G Évité<br>(Ligne Dégradée CPL — S3)",
                COL_BLUE,
            ),
            width="stretch",
        )

    render_section_header(
        "SECTION",
        "Tableau Récapitulatif Avant / Après & Export",
        "Toutes les mesures exactes issues de la simulation pour valider scientifiquement l'amélioration de la Couche de Communication.",
        accent_color=COL_SLATE,
    )

    display_df = pd.DataFrame(
        {
            "Scénario": report_df["full_label"],
            "Latence Classique (ms)": report_df["classic_c1_latency_ms"].round(1),
            "Latence Modèle IA (ms)": report_df["ai_c1_latency_ms"].round(1),
            "Réduction Latence (%)": report_df["latency_reduction_pct"].round(1),
            "Livraison Classique (PDR %)": report_df["classic_c1_pdr_pct"].round(1),
            "Livraison Modèle IA (PDR %)": report_df["ai_c1_pdr_pct"].round(1),
            "Alertes Perdues Classique": report_df["classic_c1_dropped_total"],
            "Alertes Perdues Modèle IA": report_df["ai_c1_dropped_total"],
            "Trafic Filtré (Edge %)": report_df["bandwidth_saved_pct"].round(1),
            "Coût 4G/5G Évité (%)": report_df["mobile_cost_saved_pct"].round(1),
            "Détection Modèle IA (%)": report_df["ai_detection_accuracy_pct"].round(1),
        }
    )

    ai_highlight_cols = [
        "Latence Modèle IA (ms)",
        "Livraison Modèle IA (PDR %)",
        "Alertes Perdues Modèle IA",
        "Détection Modèle IA (%)",
    ]
    styled_df = (
        display_df.style.set_properties(
            subset=ai_highlight_cols,
            **{"background-color": COL_GREEN_BG, "color": "#065F46", "font-weight": "700"},
        )
        .format(
            {
                "Latence Classique (ms)": "{:.1f}",
                "Latence Modèle IA (ms)": "{:.1f}",
                "Réduction Latence (%)": "{:.1f}",
                "Livraison Classique (PDR %)": "{:.1f}",
                "Livraison Modèle IA (PDR %)": "{:.1f}",
                "Trafic Filtré (Edge %)": "{:.1f}",
                "Coût 4G/5G Évité (%)": "{:.1f}",
                "Détection Modèle IA (%)": "{:.1f}",
            }
        )
    )
    st.dataframe(styled_df, width="stretch", hide_index=True)

    max_ai_lat = float(crises["ai_c1_latency_ms"].max())
    total_cl_drop = int(crises["classic_c1_dropped_total"].sum())
    total_ai_drop = int(crises["ai_c1_dropped_total"].sum())
    avg_det = float(report_df["ai_detection_accuracy_pct"].mean())
    st.markdown(
        f"""
        <div class="scada-verdict-box">
            <strong>Verdict Automatique de la Simulation :</strong>
            La passerelle pilotée par Modèle IA maintient la latence sous <strong>{max_ai_lat:.1f} ms</strong> (&lt; 50 ms — IEC 61850) dans toutes les crises,
            réduit les pertes d'alertes vitales de <strong>{total_cl_drop}</strong> à <strong>{total_ai_drop}</strong> (taux de livraison moyen de <strong>{avg_ai_pdr:.1f} %</strong>),
            avec une détection en boucle fermée de <strong>{avg_det:.1f} %</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_dl, c_exp = st.columns([1.0, 2.2])
    with c_dl:
        csv_bytes = report_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Télécharger le rapport (CSV)",
            data=csv_bytes,
            file_name="scenario_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with c_exp:
        with st.expander("Afficher la planche haute résolution prête pour PowerPoint"):
            st.image(str(config.AVANT_APRES_PNG), width="stretch")


def render_tab_ai_model() -> None:
    """Onglet 3 : Notre Modèle IA (Preuve Scientifique)."""
    artifact = load_model_artifact()
    m = artifact["metrics"]
    tuned_txt = (
        "Optimisé par recherche aléatoire stratifiée (RandomizedSearchCV — 5 plis)"
        if artifact.get("tuned")
        else "Configuration optimale validée par validation croisée stratifiée (5 plis)"
    )

    render_section_header(
        "SECTION",
        "Identité & Performances du Modèle IA Retenu",
        "Un seul modèle optimisé pilote toute la passerelle : choisi pour sa fiabilité sur les pannes critiques et sa vitesse compatible temps réel (< 5 ms).",
        accent_color=COL_BLUE,
    )

    st.markdown(
        f"""
        <div class="scada-info-box">
            <div style="font-size:1.05rem;font-weight:800;color:{COL_SLATE};">
                Modèle IA supervisé retenu : {html.escape(str(artifact['model_name']))}
            </div>
            <div style="font-size:0.89rem;color:#334155;margin-top:0.25rem;">
                {html.escape(tuned_txt)} | Jeu de test stratifié : <strong>{m['test_size']} états réseau</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpis = [
        (
            "Précision Globale (Accuracy)",
            f"{m['accuracy'] * 100:.2f} %",
            f"Part des diagnostics justes sur {m['test_size']} cas de test",
            COL_BLUE,
        ),
        (
            "Score F1 Macro",
            f"{m['f1_macro'] * 100:.2f} %",
            "Équilibre global entre précision et sensibilité sur les 4 classes",
            COL_BLUE,
        ),
        (
            "Rappel Situations Critiques",
            f"{m['critical_recall'] * 100:.2f} %",
            "Capacité à ne jamais rater une crise (panne ou attaque)",
            COL_GREEN,
        ),
        (
            "Aire sous la Courbe ROC (AUC)",
            f"{m['roc_auc_macro']:.4f}",
            "Séparation nette entre état normal et situations critiques",
            COL_GREEN,
        ),
        (
            "Temps de Décision en Périphérie (Edge)",
            f"{m['inference_latency_ms']:.3f} ms",
            "Compatible passerelle sans processeur graphique (GPU)",
            COL_SLATE,
        ),
    ]
    kpi_cols = st.columns(5)
    for col, (lbl, val, sub, color) in zip(kpi_cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="scada-ai-kpi-card" style="border-top-color:{color};">
                    <div style="font-size:0.78rem;font-weight:700;color:{COL_MUTED};min-height:2.1rem;">{html.escape(lbl)}</div>
                    <div style="font-size:1.75rem;font-weight:800;color:{color};margin:0.15rem 0;">{html.escape(val)}</div>
                    <div style="font-size:0.80rem;color:#334155;line-height:1.3;">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_section_header(
        "SECTION",
        "Fiabilité des Prédictions & Variables Décisives",
        "À gauche, la preuve que le Modèle IA ne confond pas les situations ; à droite, les mesures réseau physiques sur lesquelles il appuie ses choix.",
        accent_color=COL_SLATE,
    )

    v1, v2 = st.columns(2)
    with v1:
        with st.container(border=True):
            st.image(str(config.CONFUSION_MATRIX_PNG), width="stretch")
            st.caption(
                "Presque toutes les situations réelles tombent sur la diagonale principale : le Modèle IA ne confond pas un état normal avec une panne ou une attaque."
            )
    with v2:
        with st.container(border=True):
            st.image(str(config.FEATURE_IMPORTANCE_PNG), width="stretch")
            st.caption(
                "La décision du Modèle IA s'appuie sur des mesures physiques compréhensibles (latence, qualité du signal radio et remplissage de file), et non sur du hasard."
            )

    render_section_header(
        "SECTION",
        "Courbes de Séparation & Détail par Situation",
        "Validation détaillée de la précision et du rappel sur chacune des 4 classes (Normal, Congestion, Bruit CPL et Attaque DoS).",
        accent_color=COL_GREEN,
    )
    with st.container(border=True):
        st.image(str(config.ROC_METRICS_PNG), width="stretch")

    with st.expander(
        "Annexe Recherche et Développement (R&D) : Comment ce Modèle IA unique a été sélectionné (Comparatif 10 algorithmes)",
        expanded=False,
    ):
        bench_df = load_benchmark_results()
        st.dataframe(bench_df, width="stretch", hide_index=True)
        st.image(str(config.MODEL_COMPARISON_PNG), width="stretch")


def render_tab_explain() -> None:
    """Onglet 4 : Comprendre le Projet en 1 Minute (Pédagogique pour Étudiants & Jury)."""
    render_section_header(
        "BLOC",
        "Où se Situe Notre Travail dans le Smart Grid ?",
        "Un Smart Grid repose sur 5 couches : notre projet améliore directement la Couche de Communication, véritable autoroute des données du réseau électrique.",
        accent_color=COL_BLUE,
    )

    st.markdown(
        f"""
        <div class="scada-layers-wrap">
            <div class="scada-layer-box">
                <div style="font-size:0.74rem;font-weight:800;color:{COL_MUTED};">COUCHE 1</div>
                <div style="font-size:0.96rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Couche Physique</div>
                <div style="font-size:0.80rem;color:{COL_MUTED};">Transformateurs, panneaux solaires, batteries, compteurs</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_MUTED}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-layer-box">
                <div style="font-size:0.74rem;font-weight:800;color:{COL_MUTED};">COUCHE 2</div>
                <div style="font-size:0.96rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Couche Information</div>
                <div style="font-size:0.80rem;color:{COL_MUTED};">Format des mesures électriques et des alertes</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_GREEN}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-layer-box highlight">
                <span style="display:inline-block;background:{COL_GREEN};color:#FFFFFF;font-size:0.68rem;font-weight:800;padding:0.14rem 0.55rem;border-radius:999px;margin-bottom:0.25rem;">NOTRE PROJET</span>
                <div style="font-size:0.74rem;font-weight:800;color:{COL_BLUE};">COUCHE 3</div>
                <div style="font-size:1.00rem;font-weight:800;color:{COL_SLATE};margin:0.2rem 0;">Couche de Communication</div>
                <div style="font-size:0.81rem;font-weight:600;color:#065F46;">Passerelle adaptative pilotée par Modèle IA</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_GREEN}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-layer-box">
                <div style="font-size:0.74rem;font-weight:800;color:{COL_MUTED};">COUCHE 4</div>
                <div style="font-size:0.96rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Couche Fonctionnelle</div>
                <div style="font-size:0.80rem;color:{COL_MUTED};">Automatisation du réseau et protection SCADA</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_MUTED}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-layer-box">
                <div style="font-size:0.74rem;font-weight:800;color:{COL_MUTED};">COUCHE 5</div>
                <div style="font-size:0.96rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Couche Métier</div>
                <div style="font-size:0.80rem;color:{COL_MUTED};">Facturation, continuité de service et opérateurs</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_header(
        "SECTION",
        "Le Fonctionnement en 4 Étapes Simples",
        "Comment un message passe des équipements électriques jusqu'au centre de contrôle sans jamais rester bloqué.",
        accent_color=COL_GREEN,
    )

    st.markdown(
        f"""
        <div class="scada-flow-wrap">
            <div class="scada-flow-card">
                <svg width="30" height="30" viewBox="0 0 24 24" fill="none" style="margin-bottom:0.35rem;">
                    <rect x="2" y="3" width="20" height="18" rx="3" fill="{COL_BLUE_BG}" stroke="{COL_BLUE}" stroke-width="1.6"/>
                    <path d="M13 6L8 13H12L11 18L16 11H12L13 6Z" fill="{COL_BLUE}"/>
                </svg>
                <div style="font-size:0.98rem;font-weight:800;color:{COL_SLATE};margin-bottom:0.35rem;">Messages du Quartier</div>
                <div style="font-size:0.86rem;color:#334155;">Trois niveaux d'urgence arrivent ensemble : alertes de panne vitales, commandes solaires/batteries et relevés des foyers.</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_BLUE}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-flow-card protected">
                <svg width="30" height="30" viewBox="0 0 24 24" fill="none" style="margin-bottom:0.35rem;">
                    <rect x="5" y="5" width="14" height="14" rx="2" fill="{COL_BLUE}" />
                    <path d="M9 1V5M15 1V5M9 19V23M15 19V23M1 9H5M1 15H5M19 9H23M19 15H23" stroke="{COL_BLUE}" stroke-width="1.8" stroke-linecap="round"/>
                </svg>
                <div style="font-size:0.98rem;font-weight:800;color:{COL_SLATE};margin-bottom:0.35rem;">Diagnostic par Modèle IA (&lt; 5 ms)</div>
                <div style="font-size:0.86rem;color:#334155;">6 mesures réseau analysées en direct (débit, remplissage, signal, pertes, latence, rafales) sans carte graphique.</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_GREEN}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-flow-card protected">
                <svg width="30" height="30" viewBox="0 0 24 24" fill="none" style="margin-bottom:0.35rem;">
                    <polygon points="3,5 21,5 14,13 14,20 10,20 10,13" fill="{COL_GREEN}"/>
                </svg>
                <div style="font-size:0.98rem;font-weight:800;color:{COL_SLATE};margin-bottom:0.35rem;">3 Réflexes de Protection</div>
                <div style="font-size:0.86rem;color:#334155;">Priorité Qualité de Service (QoS), Filtrage Local en Périphérie (Edge) des doublons et Secours 4G/5G sélectif.</div>
            </div>
            <div class="scada-flow-arrow">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none"><path d="M5 12H19M19 12L13 6M19 12L13 18" stroke="{COL_GREEN}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </div>
            <div class="scada-flow-card">
                <svg width="30" height="30" viewBox="0 0 24 24" fill="none" style="margin-bottom:0.35rem;">
                    <path d="M12 2L20 6V12C20 17 16.5 21 12 22C7.5 21 4 17 4 12V6L12 2Z" fill="{COL_GREEN}"/>
                    <path d="M8.5 12.5L11 15L15.5 9.5" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <div style="font-size:0.98rem;font-weight:800;color:{COL_SLATE};margin-bottom:0.35rem;">Centre de Supervision Protégé</div>
                <div style="font-size:0.86rem;color:#334155;">Alertes livrées sous 50 ms (Norme Temps Réel — IEC 61850) avec plus de 99 % de fiabilité.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_header(
        "SECTION",
        "Les 3 Priorités de Trafic (Analogie Routière)",
        "Toutes les données électriques n'ont pas la même urgence : une alerte de panne ne doit jamais attendre derrière un simple relevé de compteur.",
        accent_color=COL_AMBER,
    )

    pr1, pr2, pr3 = st.columns(3)
    with pr1:
        st.markdown(
            f"""
            <div class="scada-prio-card" style="background:{COL_RED_BG};border:2px solid {COL_RED};">
                <div style="font-size:0.78rem;font-weight:800;color:{COL_RED};text-transform:uppercase;">Priorité 1 — Critique</div>
                <div style="font-size:1.12rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Ambulance toutes sirènes hurlantes</div>
                <div style="font-size:0.88rem;color:#334155;margin-bottom:0.55rem;">
                    <strong>Équipements :</strong> Relais de Protection Électrique (IED / PMU) sur court-circuit ou surtension.
                </div>
                <div style="font-size:0.85rem;font-weight:800;color:{COL_RED};">
                    Délai maximal : &lt; 50 ms (Norme IEC 61850)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with pr2:
        st.markdown(
            f"""
            <div class="scada-prio-card" style="background:{COL_AMBER_BG};border:2px solid {COL_AMBER};">
                <div style="font-size:0.78rem;font-weight:800;color:{COL_AMBER};text-transform:uppercase;">Priorité 2 — Contrôle</div>
                <div style="font-size:1.12rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Bus prioritaire</div>
                <div style="font-size:0.88rem;color:#334155;margin-bottom:0.55rem;">
                    <strong>Équipements :</strong> Pilotage des onduleurs solaires photovoltaïques et batteries de stockage.
                </div>
                <div style="font-size:0.85rem;font-weight:800;color:{COL_AMBER};">
                    Délai maximal : &lt; 200 ms
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with pr3:
        st.markdown(
            f"""
            <div class="scada-prio-card" style="background:#F8FAFC;border:2px solid #475569;">
                <div style="font-size:0.78rem;font-weight:800;color:#475569;text-transform:uppercase;">Priorité 3 — Routinier</div>
                <div style="font-size:1.12rem;font-weight:800;color:{COL_SLATE};margin:0.25rem 0;">Voitures ordinaires</div>
                <div style="font-size:0.88rem;color:#334155;margin-bottom:0.55rem;">
                    <strong>Équipements :</strong> Relevés périodiques des Compteurs Intelligents dans les logements.
                </div>
                <div style="font-size:0.85rem;font-weight:800;color:#334155;">
                    Délai maximal : Quelques secondes (filtrables localement)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header(
        "SECTION",
        "Résumé Avant / Après & Mini-Glossaire",
        "Les 4 différences majeures apportées par notre solution et la définition simple de chaque terme technique.",
        accent_color=COL_SLATE,
    )

    rep = load_scenario_report()
    rep_crises = rep[rep["scenario_key"] != "S1_Normal"]
    cl_min = float(rep_crises["classic_c1_latency_ms"].min())
    cl_max = float(rep_crises["classic_c1_latency_ms"].max())
    ai_min = float(rep_crises["ai_c1_latency_ms"].min())
    ai_max = float(rep_crises["ai_c1_latency_ms"].max())
    bw_vals = rep.loc[
        rep["scenario_key"].isin(["S2_Congestion", "S4_Attaque_DoS"]),
        "bandwidth_saved_pct",
    ]
    bw_min, bw_max = float(bw_vals.min()), float(bw_vals.max())
    s3_save = float(
        rep.loc[rep["scenario_key"] == "S3_Degradation_Lien", "mobile_cost_saved_pct"].iloc[0]
    )

    rows_avant_apres = [
        (
            "Organisation de la file d'attente",
            "Tous les messages attendent à la suite sans priorité",
            "Les alertes urgentes passent devant grâce à la Qualité de Service (QoS)",
        ),
        (
            "Délai des alertes de panne en crise",
            f"{cl_min:.0f} à {cl_max:.0f} ms (dépasse les 50 ms autorisés)",
            f"{ai_min:.1f} à {ai_max:.1f} ms (toujours sous 50 ms)",
        ),
        (
            "Messages inutiles ou d'attaque",
            "100 % transmis même s'ils bloquent la ligne",
            f"{bw_min:.0f} à {bw_max:.0f} % bloqués localement par Filtrage Local en Périphérie (Edge)",
        ),
        (
            "Coût du secours mobile 4G/5G",
            "Aucun secours (pertes) ou bascule totale très coûteuse",
            f"Bascule réservée aux urgences ({s3_save:.1f} % d'économie 4G/5G)",
        ),
    ]
    tr_html = "".join(
        f"""
        <tr>
            <td style="padding:10px 12px;border-bottom:1px solid {COL_BORDER};font-weight:700;color:{COL_SLATE};">{html.escape(crit)}</td>
            <td style="padding:10px 12px;border-bottom:1px solid {COL_BORDER};background:{COL_RED_BG};color:#991B1B;">{html.escape(av)}</td>
            <td style="padding:10px 12px;border-bottom:1px solid {COL_BORDER};background:{COL_GREEN_BG};color:#065F46;font-weight:600;">{html.escape(ap)}</td>
        </tr>
        """
        for crit, av, ap in rows_avant_apres
    )
    st.markdown(
        f"""
        <table style="width:100%;border-collapse:collapse;background:#FFFFFF;border:1px solid {COL_BORDER};border-radius:10px;overflow:hidden;font-size:0.91rem;margin-bottom:0.85rem;">
            <thead>
                <tr style="background:#F1F5F9;text-align:left;">
                    <th style="padding:10px 12px;border-bottom:2px solid {COL_BORDER};width:24%;color:{COL_SLATE};">Critère</th>
                    <th style="padding:10px 12px;border-bottom:2px solid {COL_BORDER};width:38%;color:{COL_RED};">Avant — File Premier Arrivé, Premier Servi (FIFO)</th>
                    <th style="padding:10px 12px;border-bottom:2px solid {COL_BORDER};width:38%;color:{COL_GREEN};">Après — Passerelle Adaptative (Modèle IA)</th>
                </tr>
            </thead>
            <tbody>{tr_html}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="scada-glossary-grid">
            <div class="scada-glossary-item"><strong>Réseau Électrique Intelligent (Smart Grid)</strong><br/>Réseau électrique modernisé intégrant solaire, batteries et capteurs communicants pour équilibrer l'énergie.</div>
            <div class="scada-glossary-item"><strong>Courants Porteurs en Ligne (CPL)</strong><br/>Technologie qui transmet les données directement sur les câbles électriques sans abonnement mobile.</div>
            <div class="scada-glossary-item"><strong>Qualité de Service (QoS)</strong><br/>Mécanisme de tri qui donne une voie prioritaire absolue aux alertes critiques devant le trafic ordinaire.</div>
            <div class="scada-glossary-item"><strong>Taux de Livraison des Alertes (PDR)</strong><br/>Pourcentage des alertes critiques émises qui arrivent effectivement jusqu'au centre de contrôle sans perte.</div>
            <div class="scada-glossary-item"><strong>Attaque par Déni de Service (DoS)</strong><br/>Saturation volontaire d'un équipement réseau par un déluge de faux messages répétitifs.</div>
            <div class="scada-glossary-item"><strong>Centre de Supervision (SCADA) &amp; Norme IEC 61850</strong><br/>Salle de contrôle électrique où toute alerte de défaut critique doit arriver en moins de 50 millisecondes.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Point d'entrée principal de l'interface salle de contrôle SCADA."""
    sim = init_simulator_state()
    inject_industrial_css(
        transition_id=int(st.session_state.get("transition_id", 0)),
        flash_active=bool(st.session_state.get("flash_active", False)),
    )

    st.markdown(
        """
        <div class="scada-header">
            <div class="scada-layer-badge">COUCHE DE COMMUNICATION (COMMUNICATION LAYER) — SMART GRID</div>
            <h1>Passerelle de Communication Adaptative — Couche de Communication Smart Grid</h1>
            <p>Démonstration interactive : Réseau Classique sans adaptation vs Passerelle pilotée par Modèle IA</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Démo Interactive : Avant / Après",
            "Bilan Comparatif (Scénarios S1 à S4)",
            "Notre Modèle IA (Preuve Scientifique)",
            "Comprendre le Projet en 1 Minute",
        ]
    )

    with tab1:
        render_tab_live_demo(sim)
    with tab2:
        render_tab_comparison()
    with tab3:
        render_tab_ai_model()
    with tab4:
        render_tab_explain()


if __name__ == "__main__":
    main()
