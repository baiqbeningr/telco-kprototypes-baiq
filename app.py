"""
Telco Customer Churn Intelligence: Segmentasi Data Campuran K-Prototypes
Tugas Mata Kuliah Data Mining | Departemen Statistika, FSAD ITS
Disusun oleh: Baiq Bening Rahmadiani (5003241094)

Jalankan notebook `telco_kprototypes_analysis.ipynb` sampai sel terakhir
agar keempat file artefak terbentuk, lalu jalankan: streamlit run app.py
"""
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Telco Churn Intelligence | K-Prototypes",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# KONSTANTA & SISTEM WARNA KONSISTEN (HYBRID DARK SHELL + LIGHT CONTENT)
# ==============================================================================
BASE = Path(__file__).parent
FILES = {
    "artefak": BASE / "telco_kproto_artefak.joblib",
    "data": BASE / "telco_clustered_data.csv",
    "k_eval": BASE / "telco_k_eval.csv",
    "gamma_eval": BASE / "telco_gamma_eval.csv",
}

TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GOLD = "#EAB308"          # Kuning Telco utama (kontras tinggi di permukaan terang)
GOLD_BRIGHT = "#FACC15"   # Kuning cerah untuk aksen di permukaan gelap
GOLD_DEEP = "#A16207"
GRAY_NEUTRAL = "#64748B"  # Abu-abu netral konsisten untuk kategori No / Baseline

# Konsistensi warna global: Yes selalu Kuning, No selalu Abu-abu
BINARY_COLORS = {"Yes": GOLD, "No": GRAY_NEUTRAL}

# Variasi warna segmen terurut berdasarkan prioritas risiko (konsisten di semua tab)
SEGMENT_PALETTE = [
    "#EAB308",  # Prioritas 1: Kuning Telco (Risiko Tertinggi)
    "#EA580C",  # Prioritas 2: Amber Gelap (Risiko Sedang)
    "#0284C7",  # Prioritas 3: Signal Blue (Risiko Rendah, Nilai Tinggi)
    "#475569",  # Prioritas 4: Slate Charcoal (Sangat Stabil)
    "#7C3AED",  # Fallback k > 4
    "#059669",  # Fallback k > 5
]

# Skala heatmap terang ke kuning pekat agar teks gelap selalu terbaca jelas
HEATMAP_GOLD_LIGHT = [
    [0.00, "#F1F5F9"],
    [0.32, "#FEF9C3"],
    [0.68, "#FDE047"],
    [1.00, "#EAB308"],
]

BULAN = [6, 12, 24, 36, 48, 60]
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ==============================================================================
# GLOBAL CSS: SUASANA GELAP MODERN + PANEL TEKS TERANG MUDAH DIBACA
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap');

    :root {
        --shell-dark: #141821;
        --shell-deep: #0D1017;
        --surface-page: #F5F6F8;
        --surface-card: #FFFFFF;
        --gold-bright: #FACC15;
        --gold-rich: #EAB308;
        --gold-dark: #A16207;
        --text-dark: #0F172A;
        --text-body: #334155;
        --text-muted: #64748B;
    }

    html, body, .stApp {
        background-color: var(--shell-dark) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-image:
            radial-gradient(circle at 10% 0%, rgba(250, 204, 21, 0.12), transparent 34%),
            radial-gradient(circle at 90% 4%, rgba(234, 179, 8, 0.08), transparent 30%);
    }

    [data-testid="stHeader"] {
        background: rgba(13, 16, 23, 0.88) !important;
        backdrop-filter: blur(10px);
    }

    .block-container {
        padding-top: 1.35rem !important;
        padding-bottom: 2.8rem !important;
        max-width: 1420px;
    }

    /* ---------------- SIDEBAR GELAP ELEGAN ---------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1118 0%, #141821 100%) !important;
        border-right: 1px solid rgba(250, 204, 21, 0.22);
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {
        color: #E2E8F0 !important;
    }
    /* Dropdown di sidebar tetap terang supaya opsi tajam dibaca */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-radius: 10px !important;
        border: 1px solid rgba(250, 204, 21, 0.45) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #FEF08A !important;
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] span {
        color: #0F172A !important;
    }

    /* ---------------- KEYFRAME ANIMATIONS ---------------- */
    @keyframes shinySweep {
        0%   { transform: translateX(-140%) skewX(-24deg); opacity: 0; }
        16%  { opacity: 0.78; }
        50%  { transform: translateX(260%) skewX(-24deg); opacity: 0; }
        100% { transform: translateX(260%) skewX(-24deg); opacity: 0; }
    }

    @keyframes goldGradientFlow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseBeacon {
        0%, 100% { box-shadow: 0 0 0 0 rgba(250, 204, 21, 0.70); }
        50%      { box-shadow: 0 0 0 8px rgba(250, 204, 21, 0); }
    }

    /* ---------------- HERO BANNER (GELAP + KUNING SHINY) ---------------- */
    .hero-shell {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, #0D1017 0%, #171B26 62%, #241F0D 100%);
        border: 1px solid rgba(250, 204, 21, 0.35);
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 16px;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.40), inset 0 1px 0 rgba(250, 204, 21, 0.25);
        animation: fadeSlideUp 0.5s ease-out;
    }
    .hero-shell::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 34%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(250, 204, 21, 0.14), transparent);
        animation: shinySweep 6s ease-in-out infinite;
        pointer-events: none;
    }
    .hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin-bottom: 11px;
    }
    .course-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 13px;
        border-radius: 999px;
        background: rgba(250, 204, 21, 0.14);
        border: 1px solid rgba(250, 204, 21, 0.45);
        color: #FDE047;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .beacon-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #FACC15;
        animation: pulseBeacon 2.2s infinite;
    }
    .credit-badge {
        padding: 5px 13px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(226, 232, 240, 0.22);
        color: #F8FAFC;
        font-size: 0.80rem;
        font-weight: 600;
    }
    .credit-badge span {
        color: #FACC15;
        font-family: 'JetBrains Mono', monospace;
    }
    .hero-title {
        font-size: 2.02rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 8px 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #FDE047 46%, #FACC15 72%, #FFFFFF 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: goldGradientFlow 6.5s linear infinite;
    }
    .hero-subtitle {
        color: #E2E8F0;
        font-size: 0.94rem;
        line-height: 1.55;
        max-width: 980px;
        margin: 0;
    }

    /* ---------------- 4-STAGE PIPELINE STEPPER (KARTU TERANG DI ATAS LATAR GELAP) ---------------- */
    .flow-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 16px;
        animation: fadeSlideUp 0.6s ease-out;
    }
    @media (max-width: 900px) {
        .flow-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .flow-step {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #FACC15;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.24);
        transition: transform 0.24s ease, box-shadow 0.24s ease;
    }
    .flow-step:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 26px rgba(250, 204, 21, 0.18);
    }
    .flow-num {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 800;
        color: #FACC15;
        background: #0F172A;
        padding: 2px 8px;
        border-radius: 999px;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }
    .flow-title {
        font-size: 0.88rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 3px;
    }
    .flow-desc {
        font-size: 0.77rem;
        color: #475569;
        line-height: 1.42;
    }

    /* ---------------- TABS BAR GELAP + PANEL KONTEN TERANG ---------------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0D1017;
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(250, 204, 21, 0.25);
        margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 10px 18px !important;
        color: #CBD5E1 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        transition: all 0.22s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #FFFFFF !important;
        background: rgba(250, 204, 21, 0.12) !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #FACC15 0%, #EAB308 100%) !important;
        color: #090B10 !important;
        font-weight: 800 !important;
        box-shadow: 0 6px 16px rgba(250, 204, 21, 0.30);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Panel isi setiap Tab berwarna terang dengan teks gelap tajam */
    .stTabs [data-baseweb="tab-panel"] {
        background: #F4F5F7 !important;
        border: 1px solid rgba(250, 204, 21, 0.32);
        border-radius: 18px;
        padding: 22px 24px 26px 24px !important;
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
        color: #0F172A !important;
    }
    .stTabs [data-baseweb="tab-panel"] p,
    .stTabs [data-baseweb="tab-panel"] li,
    .stTabs [data-baseweb="tab-panel"] label,
    .stTabs [data-baseweb="tab-panel"] h1,
    .stTabs [data-baseweb="tab-panel"] h2,
    .stTabs [data-baseweb="tab-panel"] h3,
    .stTabs [data-baseweb="tab-panel"] h4 {
        color: #0F172A !important;
    }
    .stTabs [data-baseweb="tab-panel"] .stCaption,
    .stTabs [data-baseweb="tab-panel"] .stCaption p {
        color: #475569 !important;
    }

    /* ---------------- STAGE INTRO & NEXT TRANSITION (TERANG + AKSEN HITAM-KUNING) ---------------- */
    .stage-box {
        background: linear-gradient(90deg, #FEFCE8 0%, #FFFFFF 55%);
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F172A;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        animation: fadeSlideUp 0.4s ease-out;
    }
    .stage-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 800;
        color: #A16207;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }
    .stage-text {
        font-size: 0.90rem;
        color: #1E293B !important;
        line-height: 1.55;
        margin: 0;
    }

    .next-box {
        margin-top: 22px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #EAB308;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    }
    .next-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #0F172A;
        background: #FEF08A;
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .next-copy {
        font-size: 0.87rem;
        color: #334155 !important;
        margin-top: 6px;
        line-height: 1.52;
    }

    /* ---------------- SECTION HEADER ---------------- */
    .sec-head {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 18px 0 10px 0;
    }
    .sec-bar {
        width: 5px;
        height: 22px;
        border-radius: 4px;
        background: linear-gradient(180deg, #0F172A 0%, #EAB308 100%);
    }
    .sec-title {
        font-size: 1.10rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
    }

    /* ---------------- SHINY PERSONA CARDS (PUTIH BERSIH + TEKS GELAP) ---------------- */
    .persona-card {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
        color: #0F172A;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        animation: fadeSlideUp 0.5s ease-out;
    }
    .persona-card::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 42%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(250, 204, 21, 0.16), transparent);
        animation: shinySweep 6.8s ease-in-out infinite;
        pointer-events: none;
    }
    .persona-card:hover {
        transform: translateY(-4px);
        border-color: #EAB308;
        box-shadow: 0 14px 28px rgba(15, 23, 42, 0.12);
    }
    .persona-card h4 {
        margin: 0 0 8px 0;
        font-size: 1.00rem;
        font-weight: 800;
        color: #0F172A !important;
    }
    .persona-meta {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 12px;
    }
    .pill-tag {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .pill-sub {
        font-size: 0.76rem;
        color: #475569;
        font-weight: 700;
    }
    .persona-stat-row {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        margin-bottom: 12px;
        padding: 10px;
        border-radius: 10px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
    }
    .pstat-label {
        font-size: 0.69rem;
        color: #64748B;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pstat-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.98rem;
        font-weight: 800;
        color: #0F172A;
    }
    .persona-body {
        font-size: 0.83rem;
        line-height: 1.52;
        color: #334155;
    }
    .persona-body b {
        color: #0F172A;
    }
    .persona-strat {
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px dashed #CBD5E1;
        font-size: 0.81rem;
        line-height: 1.5;
        color: #1E293B;
    }

    /* Sidebar dark chips */
    .side-model-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        margin-top: 8px;
    }
    .side-chip {
        background: #1B202C;
        border: 1px solid rgba(250, 204, 21, 0.24);
        border-radius: 10px;
        padding: 8px 10px;
    }
    .side-chip-k {
        font-size: 0.68rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .side-chip-v {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.96rem;
        font-weight: 700;
        color: #FACC15;
    }
    .legend-card {
        background: #1B202C;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 8px;
        font-size: 0.78rem;
    }
    .legend-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin: 5px 0;
        color: #E2E8F0;
    }
    .swatch {
        width: 11px;
        height: 11px;
        border-radius: 3px;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Download button & expander polish */
    .stDownloadButton button {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%) !important;
        color: #FACC15 !important;
        font-weight: 700 !important;
        border: 1px solid #EAB308 !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.2rem !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    .stDownloadButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.22) !important;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
    }

    .footer-bar {
        margin-top: 26px;
        padding-top: 14px;
        border-top: 1px solid rgba(250, 204, 21, 0.22);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 0.80rem;
        color: #CBD5E1;
    }
    .footer-bar strong {
        color: #FACC15;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PEMUATAN ARTEFAK & DATA
# ==============================================================================
missing = [str(p.name) for p in FILES.values() if not p.exists()]
if missing:
    st.error("Artefak belum lengkap: " + ", ".join(missing))
    st.info(
        "Jalankan notebook `telco_kprototypes_analysis.ipynb` sampai sel terakhir, "
        "lalu letakkan keempat file artefak di folder yang sama dengan `app.py`."
    )
    st.stop()


@st.cache_resource
def load_artefak(path: str) -> dict:
    return joblib.load(path)


@st.cache_data
def load_tables(data_path: str, k_path: str, g_path: str):
    data = pd.read_csv(data_path)
    data["Cluster"] = data["Cluster"].astype(int)
    return data, pd.read_csv(k_path), pd.read_csv(g_path)


ART = load_artefak(str(FILES["artefak"]))
DF, K_EVAL, G_EVAL = load_tables(str(FILES["data"]), str(FILES["k_eval"]), str(FILES["gamma_eval"]))

NUM_COLS, CAT_COLS = ART["num_cols"], ART["cat_cols"]
PERSONA = {int(k): v for k, v in ART["persona_map"].items()}
NUM_MEANS = pd.Series(ART["num_means"])[NUM_COLS]
NUM_STDS = pd.Series(ART["num_stds"])[NUM_COLS]
CENT_Z = np.asarray(ART["centroids_num_z"], dtype=float)
CENT_CAT = np.asarray(ART["centroids_cat"]).astype(str)
ORDER = sorted(PERSONA, key=lambda c: PERSONA[c]["prioritas"])
COLOR = {c: SEGMENT_PALETTE[i % len(SEGMENT_PALETTE)] for i, c in enumerate(ORDER)}
LABEL = {c: f"K{c} | {PERSONA[c]['persona']}" for c in ORDER}
BASELINE = DF["Churn_Flag"].mean() * 100
DF["Segmen"] = DF["Cluster"].map(LABEL)


# ==============================================================================
# KOMPONEN HELPER VISUAL, ANIMASI ANGKA & PLOTLY CRISP LIGHT-SURFACE
# ==============================================================================
def fmt_usd(x: float) -> str:
    return f"${x:,.2f}"


def section_header(title: str):
    st.markdown(
        f'<div class="sec-head"><div class="sec-bar"></div><div class="sec-title">{html.escape(title)}</div></div>',
        unsafe_allow_html=True,
    )


def stage_intro(kicker: str, text: str):
    st.markdown(
        f"""
        <div class="stage-box">
            <div class="stage-kicker">{html.escape(kicker)}</div>
            <p class="stage-text">{text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def next_transition(label: str, copy: str):
    st.markdown(
        f"""
        <div class="next-box">
            <div class="next-label">{html.escape(label)}</div>
            <div class="next-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_animated_kpis(cards_data: list, height: int = 160):
    """
    Merender KPI Cards terang beraksen Hitam-Kuning dengan teks gelap tajam,
    efek shiny sweep diagonal, dan animasi angka count-up JavaScript.
    """
    payload = json.dumps(cards_data)
    cols = len(cards_data)
    html_block = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&family=JetBrains+Mono:wght@600;700;800&display=swap" rel="stylesheet">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: transparent;
        font-family: 'Inter', sans-serif;
        color: #0F172A;
        overflow: hidden;
        padding: 4px 2px;
      }}
      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat({cols}, minmax(0, 1fr));
        gap: 14px;
      }}
      @media (max-width: 780px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      .kpi-card {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(160deg, #FFFFFF 0%, #FFFDF5 100%);
        border: 1px solid #E2E8F0;
        border-radius: 15px;
        padding: 16px 18px 15px 18px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        opacity: 0;
        transform: translateY(10px);
        animation: cardIn 0.52s ease forwards;
      }}
      .kpi-card:hover {{
        transform: translateY(-4px);
        border-color: #EAB308;
        box-shadow: 0 14px 30px rgba(15, 23, 42, 0.14), 0 0 0 2px rgba(250, 204, 21, 0.28);
      }}
      .kpi-card::before {{
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: var(--accent, #EAB308);
      }}
      .kpi-card::after {{
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 46%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(250, 204, 21, 0.26), rgba(255, 255, 255, 0.55), transparent);
        animation: sweep 4.6s ease-in-out infinite;
        pointer-events: none;
      }}
      @keyframes cardIn {{
        to {{ opacity: 1; transform: translateY(0); }}
      }}
      @keyframes sweep {{
        0%   {{ transform: translateX(-160%) skewX(-24deg); opacity: 0; }}
        18%  {{ opacity: 1; }}
        52%  {{ transform: translateX(280%) skewX(-24deg); opacity: 0; }}
        100% {{ transform: translateX(280%) skewX(-24deg); opacity: 0; }}
      }}
      .kpi-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 10px;
      }}
      .kpi-label {{
        font-size: 0.73rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
      }}
      .kpi-pill {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 999px;
        background: #0F172A;
        color: #FACC15;
        white-space: nowrap;
      }}
      .kpi-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.15;
        color: #0F172A;
        margin-bottom: 8px;
      }}
      .kpi-sub {{
        font-size: 0.79rem;
        color: #334155;
        font-weight: 600;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
    </style>
    </head>
    <body>
      <div class="kpi-grid" id="grid"></div>
      <script>
        const cards = {payload};
        const grid = document.getElementById("grid");

        function formatNum(val, decimals, prefix, suffix) {{
          const formatted = Number(val).toLocaleString("en-US", {{
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
          }});
          return (prefix || "") + formatted + (suffix || "");
        }}

        cards.forEach((c, idx) => {{
          const el = document.createElement("div");
          el.className = "kpi-card";
          el.style.setProperty("--accent", c.accent || "#EAB308");
          el.style.animationDelay = (idx * 90) + "ms";
          const valId = "kpi_val_" + idx;
          el.innerHTML = `
            <div class="kpi-head">
              <div class="kpi-label">${{c.label}}</div>
              ${{c.badge ? `<div class="kpi-pill">${{c.badge}}</div>` : ""}}
            </div>
            <div class="kpi-val" id="${{valId}}">${{c.fallback_text || "0"}}</div>
            <div class="kpi-sub">${{c.sub || ""}}</div>
          `;
          grid.appendChild(el);

          if (c.target !== null && c.target !== undefined && !isNaN(c.target)) {{
            const target = Number(c.target);
            const decimals = c.decimals || 0;
            const duration = 950 + idx * 140;
            const start = performance.now();
            const node = document.getElementById(valId);

            function tick(now) {{
              const p = Math.min((now - start) / duration, 1);
              const eased = 1 - Math.pow(1 - p, 3);
              const current = target * eased;
              node.textContent = formatNum(current, decimals, c.prefix, c.suffix);
              if (p < 1) {{
                requestAnimationFrame(tick);
              }} else {{
                node.textContent = formatNum(target, decimals, c.prefix, c.suffix);
              }}
            }}
            requestAnimationFrame(tick);
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html_block, height=height, scrolling=False)


def show(fig, height: int = 380, legend_top: bool = True):
    """Render grafik Plotly berlatar putih bersih dengan teks gelap tajam dan tooltip Hitam-Kuning."""
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_DARK),
        title=dict(font=dict(size=14, color=TEXT_DARK), x=0.02, xanchor="left"),
        margin=dict(l=18, r=18, t=58, b=24),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor=GOLD_BRIGHT,
            font=dict(family="Inter, sans-serif", size=12, color="#F8FAFC"),
        ),
    )
    fig.update_xaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#1E293B"),
        title_font=dict(color="#334155"),
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#1E293B"),
        title_font=dict(color="#334155"),
    )
    if legend_top:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(255,255,255,0.8)",
                font=dict(size=11, color="#0F172A"),
            )
        )
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


# ==============================================================================
# SIDEBAR: KONTROL FILTER, PARAMETER MODEL & LEGENDA WARNA KONSISTEN
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding:4px 0 10px 0;">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.70rem;color:#FACC15;
                        letter-spacing:0.10em;font-weight:700;">TELCO ANALYTICS SUITE</div>
            <div style="font-size:1.12rem;font-weight:800;color:#F8FAFC;margin-top:2px;">
                Kontrol & Parameter
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f_contract = st.multiselect("Tipe Kontrak (Contract)", sorted(DF["Contract"].unique()), default=sorted(DF["Contract"].unique()))
    f_internet = st.multiselect(
        "Layanan Internet (InternetService)", sorted(DF["InternetService"].unique()), default=sorted(DF["InternetService"].unique())
    )
    f_senior = st.multiselect("Status Lansia (SeniorCitizen)", ["No", "Yes"], default=["No", "Yes"])
    f_segmen = st.multiselect("Segmen Klaster", [LABEL[c] for c in ORDER], default=[LABEL[c] for c in ORDER])

    FDF = DF[
        DF["Contract"].isin(f_contract)
        & DF["InternetService"].isin(f_internet)
        & DF["SeniorCitizen"].isin(f_senior)
        & DF["Segmen"].isin(f_segmen)
    ]

    st.markdown(
        f"""
        <div class="side-chip" style="margin-top:6px;">
            <div class="side-chip-k">Populasi Aktif pada Filter</div>
            <div class="side-chip-v" style="font-size:1.18rem;">{len(FDF):,} <span style="font-size:0.76rem;color:#CBD5E1;">/ {len(DF):,} ({len(FDF)/len(DF)*100:.1f}%)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Filter memengaruhi Tahap 01 dan Tahap 03. Tahap 02 dan Tahap 04 menggunakan data penuh.")

    st.divider()
    st.markdown(
        """
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#FACC15;
                    letter-spacing:0.08em;font-weight:700;">KONFIGURASI K-PROTOTYPES</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="side-model-grid">
            <div class="side-chip"><div class="side-chip-k">Klaster (k)</div><div class="side-chip-v">{ART['final_k']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Bobot Gamma</div><div class="side-chip-v">{ART['final_gamma']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Inisialisasi</div><div class="side-chip-v">{ART['final_init']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Silhouette</div><div class="side-chip-v">{ART['final_silhouette']:.4f}</div></div>
        </div>
        <div class="side-chip" style="margin-top:8px;">
            <div class="side-chip-k">Cost Akhir (Jarak Huang Total)</div>
            <div class="side-chip-v">{ART['final_cost']:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        """
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#FACC15;
                    letter-spacing:0.08em;font-weight:700;">STANDAR WARNA KATEGORI</div>
        <div class="legend-card">
            <div class="legend-row"><span class="swatch" style="background:#EAB308;"></span><span><b>Yes / Prioritas 1</b> (Kuning Telco)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#64748B;"></span><span><b>No / Baseline</b> (Abu-abu Netral)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#EA580C;"></span><span><b>Prioritas 2</b> (Amber Gelap)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#0284C7;"></span><span><b>Prioritas 3</b> (Signal Blue)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        """
        <div style="font-size:0.76rem;color:#CBD5E1;line-height:1.5;">
            <div style="color:#FACC15;font-weight:700;">Tugas Mata Kuliah Data Mining</div>
            <div>Departemen Statistika, FSAD ITS</div>
            <div style="margin-top:6px;color:#FFFFFF;font-weight:700;">Baiq Bening Rahmadiani</div>
            <div style="font-family:'JetBrains Mono',monospace;color:#FDE047;">NRP 5003241094</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if FDF.empty:
    st.warning("Tidak ada pelanggan yang memenuhi kombinasi filter saat ini. Longgarkan filter pada panel samping.")
    st.stop()


# ==============================================================================
# HERO BANNER & ALUR ANALISIS 4 TAHAP
# ==============================================================================
st.markdown(
    """
    <div class="hero-shell">
        <div class="hero-top">
            <div class="course-badge">
                <span class="beacon-dot"></span>
                <span>Tugas Mata Kuliah Data Mining | Departemen Statistika ITS</span>
            </div>
            <div class="credit-badge">
                Baiq Bening Rahmadiani <span>(5003241094)</span>
            </div>
        </div>
        <h1 class="hero-title">Telco Customer Churn Intelligence</h1>
        <p class="hero-subtitle">
            Sistem segmentasi pelanggan telekomunikasi berbasis algoritma <b>K-Prototypes</b> untuk data campuran
            (numerik dan kategorik). Klaster dibentuk sepenuhnya secara <i>unsupervised</i> tanpa melibatkan label
            <b>Churn</b>, lalu divalidasi secara eksternal terhadap dampak pendapatan, kurva daya tahan
            (<i>Kaplan-Meier</i>), dan kalkulator jarak Huang secara <i>real-time</i>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="flow-grid">
        <div class="flow-step">
            <div class="flow-num">TAHAP 01</div>
            <div class="flow-title">Diagnosis Bisnis & Data</div>
            <div class="flow-desc">Audit kualitas data, pemetaan Monthly Revenue at Risk, Simpson's Paradox, dan seleksi 10 fitur inti.</div>
        </div>
        <div class="flow-step">
            <div class="flow-num">TAHAP 02</div>
            <div class="flow-title">Kalibrasi K-Prototypes</div>
            <div class="flow-desc">Penentuan jumlah klaster (k), uji Gower Silhouette, sensitivitas bobot gamma, dan Cao vs Huang.</div>
        </div>
        <div class="flow-step">
            <div class="flow-num">TAHAP 03</div>
            <div class="flow-title">Segmen & Daya Tahan</div>
            <div class="flow-desc">Validasi eksternal churn, profil prototipe 4 persona, kurva Kaplan-Meier, dan daftar target retensi.</div>
        </div>
        <div class="flow-step">
            <div class="flow-num">TAHAP 04</div>
            <div class="flow-title">Simulasi Jarak Huang</div>
            <div class="flow-desc">Klasifikasi profil pelanggan baru dengan pemecahan jarak numerik vs kategorik secara transparan.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "01 | Diagnosis Bisnis & EDA",
        "02 | Kalibrasi Model K-Prototypes",
        "03 | Profil Segmen & Survival",
        "04 | Simulator Jarak Huang",
    ]
)

# ==============================================================================
# TAB 1: DIAGNOSIS BISNIS & EDA
# ==============================================================================
with tab1:
    stage_intro(
        "TAHAP 01 : DIAGNOSIS SKALA MASALAH & POLA DATA CAMPURAN",
        "Sebelum membentuk segmen, kita memetakan skala kebocoran pendapatan bulanan (MRR), mengungkap anomali "
        "<b>Simpson's Paradox</b> pada layanan tambahan, dan mengidentifikasi hotspot churn utama. Seluruh visualisasi "
        "menggunakan kode warna konsisten: <b>Kuning</b> untuk kategori <b>Yes / Churn</b> dan <b>Abu-abu</b> untuk <b>No / Bertahan</b>.",
    )

    churn_rate = FDF["Churn_Flag"].mean() * 100
    mrr = FDF["MonthlyCharges"].sum()
    risk = FDF.loc[FDF["Churn_Flag"] == 1, "MonthlyCharges"].sum()
    risk_pct = (risk / mrr * 100) if mrr else 0.0
    avg_yes = FDF.loc[FDF["Churn_Flag"] == 1, "MonthlyCharges"].mean()
    avg_no = FDF.loc[FDF["Churn_Flag"] == 0, "MonthlyCharges"].mean()
    delta_bl = churn_rate - BASELINE

    render_animated_kpis(
        [
            {
                "label": "Total Pelanggan",
                "target": int(len(FDF)),
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "sub": f"{int(FDF['Churn_Flag'].sum()):,} pelanggan teridentifikasi churn",
                "accent": "#0F172A",
                "badge": "POPULASI",
            },
            {
                "label": "Tingkat Churn",
                "target": round(float(churn_rate), 2),
                "decimals": 2,
                "prefix": "",
                "suffix": "%",
                "sub": f"{delta_bl:+.2f} pp dibanding baseline {BASELINE:.2f}%",
                "accent": "#EAB308",
                "badge": "CHURN = YES",
            },
            {
                "label": "Monthly Revenue at Risk",
                "target": round(float(risk), 2),
                "decimals": 2,
                "prefix": "$",
                "suffix": "",
                "sub": f"{risk_pct:.2f}% dari total MRR {fmt_usd(mrr)}",
                "accent": "#EA580C",
                "badge": "DAMPAK MRR",
            },
            {
                "label": "Rata-rata Tagihan (Churn)",
                "target": round(float(avg_yes), 2) if pd.notna(avg_yes) else None,
                "fallback_text": "-",
                "decimals": 2,
                "prefix": "$",
                "suffix": "",
                "sub": f"vs {fmt_usd(avg_no)} pada pelanggan bertahan" if pd.notna(avg_no) else "Tidak ada data pembanding",
                "accent": "#0284C7",
                "badge": "PER BULAN",
            },
        ],
        height=158,
    )

    section_header("Fenomena Simpson's Paradox pada Jumlah Add-Ons")
    mode = st.radio(
        "Pilih cakupan populasi untuk membandingkan efek pengganggu (InternetService):",
        ["Khusus Pelanggan Internet", "Semua Pelanggan"],
        horizontal=True,
    )
    base = FDF[FDF["InternetService"] != "No"] if mode == "Khusus Pelanggan Internet" else FDF
    if base.empty:
        st.info("Tidak ada pelanggan internet pada kombinasi filter aktif.")
    else:
        sp = (
            base.groupby("Total_AddOns")
            .agg(
                Jumlah=("Churn_Flag", "size"),
                Churn_Count=("Churn_Flag", "sum"),
                Churn=("Churn_Flag", "mean"),
                Avg_MC=("MonthlyCharges", "mean"),
            )
            .reset_index()
        )
        sp["Churn"] *= 100
        bar_color = GOLD if mode.startswith("Khusus") else GRAY_NEUTRAL
        fig = go.Figure(
            go.Bar(
                x=sp["Total_AddOns"],
                y=sp["Churn"],
                marker=dict(color=bar_color, line=dict(color="#0F172A", width=0.8)),
                text=sp["Churn"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(color=TEXT_DARK, size=11),
                customdata=np.stack([sp["Jumlah"], sp["Churn_Count"], sp["Avg_MC"]], axis=-1),
                hovertemplate=(
                    "<b>Total Add-Ons: %{x} layanan</b><br>"
                    "Tingkat Churn: <b>%{y:.2f}%</b><br>"
                    "Pelanggan Churn: %{customdata[1]:,.0f} dari %{customdata[0]:,.0f} orang<br>"
                    "Rata-rata Tagihan: $%{customdata[2]:,.2f}/bln"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title=f"Tingkat Churn berdasarkan Total_AddOns ({mode})",
            xaxis_title="Jumlah Add-Ons Aktif (0 sampai 6)",
            yaxis_title="Churn Rate (%)",
            yaxis_range=[0, max(float(sp["Churn"].max()) * 1.18, 10)],
        )
        fig.update_xaxes(dtick=1)
        show(fig, 370, legend_top=False)

        no_net = DF[DF["InternetService"] == "No"]
        st.caption(
            f"Pada populasi gabungan, kelompok 0 add-on bercampur dengan {len(no_net):,} pelanggan tanpa internet "
            f"(churn {no_net['Churn_Flag'].mean() * 100:.1f}%) sehingga terlihat rendah. Begitu difokuskan khusus "
            "pelanggan internet, kelompok 0 add-on justru mencetak churn tertinggi lalu turun konsisten seiring bertambahnya layanan."
        )

    section_header("Deteksi Dua Hotspot Retensi Utama")
    c1, c2 = st.columns([1.35, 1])
    with c1:
        hm_rate = FDF.pivot_table(index="Contract", columns="PaymentMethod", values="Churn_Flag", aggfunc="mean") * 100
        hm_cnt = FDF.pivot_table(index="Contract", columns="PaymentMethod", values="Churn_Flag", aggfunc="size").reindex_like(hm_rate).fillna(0)
        hm_risk = (
            FDF[FDF["Churn_Flag"] == 1]
            .pivot_table(index="Contract", columns="PaymentMethod", values="MonthlyCharges", aggfunc="sum")
            .reindex_like(hm_rate)
            .fillna(0)
        )
        custom_hm = np.dstack([hm_cnt.values, hm_risk.values])
        fig = go.Figure(
            go.Heatmap(
                z=hm_rate.round(2).values,
                x=hm_rate.columns.tolist(),
                y=hm_rate.index.tolist(),
                colorscale=HEATMAP_GOLD_LIGHT,
                text=np.where(np.isnan(hm_rate.values), "-", np.char.add(np.round(hm_rate.values, 1).astype(str), "%")),
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=12, color="#0F172A"),
                customdata=custom_hm,
                hovertemplate=(
                    "<b>Kontrak: %{y}</b><br>"
                    "Metode Bayar: %{x}<br>"
                    "Churn Rate: <b>%{z:.2f}%</b><br>"
                    "Jumlah Pelanggan: %{customdata[0]:,.0f} orang<br>"
                    "MRR at Risk: $%{customdata[1]:,.2f}/bln"
                    "<extra></extra>"
                ),
                colorbar=dict(title="Churn (%)", tickfont=dict(color="#1E293B")),
            )
        )
        fig.update_layout(title="Heatmap Hotspot: Contract vs PaymentMethod")
        show(fig, 385, legend_top=False)

    with c2:
        it = (
            FDF[FDF["InternetService"] != "No"]
            .groupby(["InternetService", "TechSupport"])
            .agg(Churn_Rate=("Churn_Flag", "mean"), Jumlah=("Churn_Flag", "size"), Churn_N=("Churn_Flag", "sum"))
            .reset_index()
        )
        if it.empty:
            st.info("Tidak ada pelanggan internet pada kombinasi filter aktif.")
        else:
            it["Churn_Rate"] *= 100
            fig = go.Figure()
            for status in ["No", "Yes"]:
                sub = it[it["TechSupport"] == status]
                if sub.empty:
                    continue
                fig.add_trace(
                    go.Bar(
                        name=f"TechSupport: {status}",
                        x=sub["InternetService"],
                        y=sub["Churn_Rate"],
                        marker=dict(color=BINARY_COLORS[status], line=dict(color="#0F172A", width=0.7)),
                        text=sub["Churn_Rate"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        textfont=dict(color=TEXT_DARK, size=11),
                        customdata=np.stack([sub["Jumlah"], sub["Churn_N"]], axis=-1),
                        hovertemplate=(
                            "<b>Internet: %{x}</b><br>"
                            f"TechSupport: <b>{status}</b><br>"
                            "Churn Rate: <b>%{y:.2f}%</b><br>"
                            "Pelanggan Churn: %{customdata[1]:,.0f} dari %{customdata[0]:,.0f} orang"
                            "<extra></extra>"
                        ),
                    )
                )
            fig.update_layout(
                barmode="group",
                title="Dampak TechSupport per Jenis Internet",
                xaxis_title="InternetService",
                yaxis_title="Churn Rate (%)",
                yaxis_range=[0, max(float(it["Churn_Rate"].max()) * 1.22, 10)],
            )
            show(fig, 385, legend_top=True)

    section_header("Sebaran Tiga Fitur Numerik Inti (Churn: Yes = Kuning, No = Abu-abu)")
    cols = st.columns(3)
    for col, var in zip(cols, NUM_COLS):
        with col:
            fig = go.Figure()
            for status in ["No", "Yes"]:
                sub_vals = FDF.loc[FDF["Churn"] == status, var]
                if var == "Total_AddOns":
                    xbins = dict(start=-0.5, end=6.5, size=1)
                    ht = (
                        f"<b>{var}: %{{x}}</b><br>"
                        f"Churn = <b>{status}</b><br>"
                        "Proporsi: <b>%{y:.2f}%</b><extra></extra>"
                    )
                else:
                    xbins = None
                    unit = " bln" if var == "tenure" else " USD"
                    ht = (
                        f"<b>{var}: %{{x}}{unit}</b><br>"
                        f"Churn = <b>{status}</b><br>"
                        "Proporsi: <b>%{y:.2f}%</b><extra></extra>"
                    )
                fig.add_trace(
                    go.Histogram(
                        x=sub_vals,
                        name=f"Churn: {status}",
                        histnorm="percent",
                        opacity=0.72 if status == "Yes" else 0.55,
                        marker=dict(color=BINARY_COLORS[status], line=dict(color="#0F172A", width=0.4)),
                        xbins=xbins,
                        nbinsx=None if var == "Total_AddOns" else 28,
                        hovertemplate=ht,
                    )
                )
            fig.update_layout(
                barmode="overlay",
                title=f"Distribusi {var}",
                xaxis_title=var,
                yaxis_title="Proporsi (%)",
            )
            if var == "Total_AddOns":
                fig.update_xaxes(dtick=1)
            show(fig, 315, legend_top=True)

    with st.expander("Dokumentasi Audit Data & Seleksi 10 Fitur Unsupervised"):
        st.markdown(
            f"""
**Audit Kualitas Data**
- Dimensi penuh: **7.043 baris x 21 kolom** dengan **0 duplikat** `customerID`.
- `TotalCharges` semula terbaca sebagai string dengan **11 baris spasi kosong** pada pelanggan ber-`tenure = 0`. Seluruhnya dikonversi ke numerik lalu diisi **0** tanpa membuang observasi.
- Selisih `TotalCharges - (tenure x MonthlyCharges)` berkorelasi **r = 0,9996**, sehingga tidak dilakukan penghapusan outlier IQR dan `TotalCharges` dikeluarkan dari jarak Euclidean agar tidak terhitung ganda.
- `SeniorCitizen` dikonversi menjadi label kategorik `No`/`Yes`, sementara `Total_AddOns` (0 sampai 6) dihitung sebelum rekode `No internet service` menjadi `No`.

**10 Fitur Inti untuk K-Prototypes**
- **3 Numerik (z-score populasi `ddof=0`):** `{', '.join(NUM_COLS)}`
- **7 Kategorik:** `{', '.join(CAT_COLS)}`

**Variabel yang Dikeluarkan secara Unsupervised**
| Variabel | Alasan Eliminasi |
|---|---|
| `customerID` | Identitas unik pelanggan, tidak bermakna sebagai jarak |
| `Churn` | Variabel target bisnis, dipisahkan khusus untuk validasi eksternal |
| `TotalCharges` | Multikolinear hampir sempurna dengan `tenure x MonthlyCharges` (r = 0,9996) |
| `gender` | Distribusi seimbang 50:50 dan bukan pembeda paket produk |
| `PhoneService` | Varians sangat rendah (90,3% pelanggan menjawab `Yes`) |
| `MultipleLines` | Bergantung secara struktural pada `PhoneService` dan tercermin pada `MonthlyCharges` |
| 6 kolom add-on | Diringkas menjadi `Total_AddOns` agar rasio numerik vs kategorik tetap seimbang |
| `Charge_Shock_Ratio` | Rata-rata identik antara bertahan (1,002) dan churn (1,003), tanpa daya pembeda |
"""
        )

    next_transition(
        "KESIMPULAN TAHAP 01 -> LANJUT KE TAHAP 02",
        "Pelanggan churn memiliki tagihan bulanan lebih tinggi dari rata-rata bertahan dan terkonsentrasi pada kontrak bulanan, "
        "Electronic check, serta Fiber optic tanpa dukungan teknis. Selanjutnya, pada <b>Tahap 02</b> kita mengkalibrasi "
        "jumlah klaster (k), bobot gamma, dan metode inisialisasi K-Prototypes dari 10 fitur terpilih.",
    )


# ==============================================================================
# TAB 2: KALIBRASI MODEL K-PROTOTYPES
# ==============================================================================
with tab2:
    fk = ART["final_k"]
    stage_intro(
        "TAHAP 02 : KALIBRASI PARAMETER K-PROTOTYPES (k, GAMMA, DAN INISIALISASI)",
        "Pemilihan konfigurasi klaster dilakukan secara sistematis melalui kombinasi <b>Metode Elbow (Cost)</b>, "
        "<b>Gower Silhouette</b> khusus data campuran (sampel n = 2.000), uji sensitivitas bobot <b>gamma</b> "
        "antara komponen numerik dan kategorik, serta perbandingan stabilitas inisialisasi <b>Cao vs Huang</b>.",
    )

    section_header("Eksperimen 1: Evaluasi Jumlah Klaster (k = 2 sampai 6, gamma = 0.5, Init Cao)")
    c1, c2 = st.columns(2)
    with c1:
        penurunan = K_EVAL["Penurunan_Cost_%"].fillna(0)
        fig = go.Figure(
            go.Scatter(
                x=K_EVAL["k"],
                y=K_EVAL["Cost"],
                mode="lines+markers",
                line=dict(color="#0F172A", width=3),
                marker=dict(size=10, color=GOLD_BRIGHT, line=dict(color="#0F172A", width=2)),
                name="Cost",
                customdata=np.stack([penurunan, K_EVAL["Min_Cluster_Pct"]], axis=-1),
                hovertemplate=(
                    "<b>Jumlah Klaster: k = %{x}</b><br>"
                    "Total Cost: <b>%{y:,.2f}</b><br>"
                    "Penurunan Cost: %{customdata[0]:.2f}%<br>"
                    "Klaster Terkecil: %{customdata[1]:.2f}%"
                    "<extra></extra>"
                ),
            )
        )
        row_k = K_EVAL[K_EVAL["k"] == fk]
        if not row_k.empty:
            fig.add_annotation(
                x=fk,
                y=float(row_k["Cost"].iloc[0]),
                text=f"Terpilih: k = {fk}",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#0F172A",
                ax=48,
                ay=-42,
                bgcolor="#0F172A",
                bordercolor=GOLD_BRIGHT,
                font=dict(color=GOLD_BRIGHT, size=11),
            )
        fig.update_layout(title="Elbow Curve (Cost K-Prototypes)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Cost")
        fig.update_xaxes(dtick=1)
        show(fig, 380, legend_top=False)

    with c2:
        fig = go.Figure(
            go.Scatter(
                x=K_EVAL["k"],
                y=K_EVAL["Gower_Silhouette"],
                mode="lines+markers",
                line=dict(color="#0284C7", width=3),
                marker=dict(size=10, color="#FFFFFF", line=dict(color="#0284C7", width=2.5)),
                name="Gower Silhouette",
                customdata=np.stack([K_EVAL["Min_Cluster_Pct"], K_EVAL["Churn_Spread_%"]], axis=-1),
                hovertemplate=(
                    "<b>Jumlah Klaster: k = %{x}</b><br>"
                    "Gower Silhouette: <b>%{y:.4f}</b><br>"
                    "Klaster Terkecil: %{customdata[0]:.2f}%<br>"
                    "Rentang Churn (Post-hoc): %{customdata[1]:.2f} pp"
                    "<extra></extra>"
                ),
            )
        )
        if not row_k.empty:
            fig.add_annotation(
                x=fk,
                y=float(row_k["Gower_Silhouette"].iloc[0]),
                text=f"Terpilih: k = {fk}",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#0F172A",
                ax=48,
                ay=42,
                bgcolor="#0F172A",
                bordercolor=GOLD_BRIGHT,
                font=dict(color=GOLD_BRIGHT, size=11),
            )
        fig.update_layout(title="Gower Silhouette Score (Sampel n = 2.000)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Silhouette")
        fig.update_xaxes(dtick=1)
        show(fig, 380, legend_top=False)

    st.dataframe(
        K_EVAL.style.format(
            {
                "Cost": "{:,.2f}",
                "Gower_Silhouette": "{:.4f}",
                "Min_Cluster_Pct": "{:.2f}",
                "Churn_Min_%": "{:.2f}",
                "Churn_Max_%": "{:.2f}",
                "Churn_Spread_%": "{:.2f}",
                "Penurunan_Cost_%": "{:.2f}",
            },
            na_rep="-",
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Meskipun k = 5 menghasilkan Gower Silhouette sedikit lebih tinggi (0,1896) daripada k = 4 (0,1736), "
        "laju penurunan cost mulai melandai setelah k = 4 (12,8% turun ke 8,7%). Pemilihan k = 4 menjaga parsimoni "
        "serta menghasilkan struktur kuadran 2x2 yang bersih dan langsung operasional bagi tim retensi."
    )

    section_header(f"Eksperimen 2: Sensitivitas Bobot Gamma (k = {fk}, Init Cao)")
    gcao = G_EVAL[G_EVAL["init"] == "Cao"].sort_values("gamma")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=gcao["gamma"].astype(str),
            y=gcao["Churn_Spread_%"],
            name="Rentang Churn (pp)",
            marker=dict(color=GOLD, line=dict(color="#0F172A", width=0.8)),
            text=gcao["Churn_Spread_%"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(color=TEXT_DARK, size=11),
            customdata=np.stack([gcao["Churn_Min_%"], gcao["Churn_Max_%"], gcao["Min_Cluster_Pct"]], axis=-1),
            hovertemplate=(
                "<b>Bobot Gamma: %{x}</b><br>"
                "Rentang Churn: <b>%{y:.2f} pp</b><br>"
                "Churn Min - Max: %{customdata[0]:.2f}% s.d. %{customdata[1]:.2f}%<br>"
                "Klaster Terkecil: %{customdata[2]:.2f}%"
                "<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=gcao["gamma"].astype(str),
            y=gcao["Gower_Silhouette"],
            name="Gower Silhouette",
            mode="lines+markers",
            line=dict(color="#0F172A", width=3),
            marker=dict(size=10, color="#FFFFFF", line=dict(color="#0F172A", width=2.5)),
            customdata=gcao["Cost"],
            hovertemplate=(
                "<b>Bobot Gamma: %{x}</b><br>"
                "Gower Silhouette: <b>%{y:.4f}</b><br>"
                "Cost Total: %{customdata:,.2f}"
                "<extra></extra>"
            ),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Rentang Churn (pp)", secondary_y=False, range=[0, float(gcao["Churn_Spread_%"].max()) * 1.24])
    fig.update_yaxes(title_text="Gower Silhouette", secondary_y=True)
    fig.update_layout(title="Stabilitas Pemisahan Churn vs Kenaikan Gower Silhouette pada Variasi Gamma", xaxis_title="Bobot Gamma")
    show(fig, 400, legend_top=True)
    st.caption(
        "Gower Silhouette naik mengikuti gamma karena jarak Gower memberi bobot 7/10 pada atribut kategorik. "
        "Rentang churn bertahan sangat stabil (43,6 hingga 44,3 pp), sehingga gamma = 0,5 dipilih sesuai panduan "
        "Huang (1997) agar fitur numerik dan kategorik berkontribusi seimbang."
    )

    section_header("Eksperimen 3: Validasi Inisialisasi Cao vs Huang (gamma = 0.5)")
    init_tbl = G_EVAL[G_EVAL["gamma"] == 0.5][
        ["init", "Cost", "Gower_Silhouette", "Churn_Min_%", "Churn_Max_%", "Churn_Spread_%", "Min_Cluster_Pct"]
    ]
    st.dataframe(
        init_tbl.style.format(
            {
                "Cost": "{:,.4f}",
                "Gower_Silhouette": "{:.4f}",
                "Churn_Min_%": "{:.2f}",
                "Churn_Max_%": "{:.2f}",
                "Churn_Spread_%": "{:.2f}",
                "Min_Cluster_Pct": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    if len(init_tbl) == 2:
        d_cost = abs(init_tbl["Cost"].diff().iloc[-1])
        st.info(
            f"Selisih cost antara Cao dan Huang hanya {d_cost:,.4f} dengan Gower Silhouette identik dan rentang churn "
            "yang praktis sama. Hasil klaster terbukti tidak bergantung pada titik awal; Cao dipilih karena "
            "berbasis densitas, deterministik, dan mudah direproduksi."
        )

    next_transition(
        "KESIMPULAN TAHAP 02 -> LANJUT KE TAHAP 03",
        f"Konfigurasi optimal terkunci pada <b>k = {fk}, gamma = {ART['final_gamma']}, inisialisasi {ART['final_init']}</b> "
        "dengan kestabilan tinggi lintas skenario. Pada <b>Tahap 03</b>, kita membedah profil keempat persona, "
        "dampak MRR masing-masing segmen, dan dinamika daya tahan pelanggan dari waktu ke waktu.",
    )


# ==============================================================================
# TAB 3: PROFIL SEGMEN, PERSONA & SURVIVAL
# ==============================================================================
with tab3:
    stage_intro(
        "TAHAP 03 : PROFIL PROTOTIPE, VALIDASI EKSTERNAL CHURN & ANALISIS DAYA TAHAN",
        "Setelah model final terbentuk tanpa melibatkan label Churn, tahap ini menerjemahkan prototipe numerik dan "
        "modus kategorik menjadi <b>4 Persona Bisnis</b> yang terurut dari risiko tertinggi (Kuning) hingga paling stabil "
        "(Slate), dilengkapi analisis <b>Kaplan-Meier</b> dan ekspor daftar target retensi.",
    )

    if len(FDF) < len(DF):
        st.info(
            "Filter panel samping sedang aktif: ukuran, rata-rata, modus, dan churn di bawah menampilkan subpopulasi "
            "terfilter, sedangkan label persona, tingkat prioritas, dan strategi merujuk pada prototipe model penuh."
        )

    valid = (
        FDF.groupby("Cluster")
        .agg(
            N=("customerID", "size"),
            Tenure=("tenure", "mean"),
            Monthly=("MonthlyCharges", "mean"),
            Total=("TotalCharges", "mean"),
            AddOns=("Total_AddOns", "mean"),
            Churn=("Churn_Flag", "mean"),
            MRR=("MonthlyCharges", "sum"),
        )
    )
    valid["Churn"] *= 100
    valid["Risk"] = FDF[FDF["Churn_Flag"] == 1].groupby("Cluster")["MonthlyCharges"].sum()
    valid["Risk"] = valid["Risk"].fillna(0)
    show_order = [c for c in ORDER if c in valid.index]

    section_header("Kartu Persona Klaster (Diurutkan dari Prioritas Retensi Tertinggi)")
    cards = st.columns(min(len(show_order), 4))
    for i, c in enumerate(show_order):
        info, v = PERSONA[c], valid.loc[c]
        modes = FDF[FDF["Cluster"] == c][CAT_COLS].mode().iloc[0]
        delta = v["Churn"] - BASELINE
        pill_text_color = "#0F172A" if COLOR[c] == GOLD else "#FFFFFF"
        val_accent = GOLD_DEEP if COLOR[c] == GOLD else COLOR[c]
        with cards[i % len(cards)]:
            st.markdown(
                f"""
                <div class="persona-card" style="border-top: 5px solid {COLOR[c]};">
                    <h4>K{c} | {html.escape(info['persona'])}</h4>
                    <div class="persona-meta">
                        <span class="pill-tag" style="background:{COLOR[c]};color:{pill_text_color};">Prioritas {info['prioritas']}</span>
                        <span class="pill-sub">{html.escape(info['risiko'])}</span>
                    </div>
                    <div class="persona-stat-row">
                        <div>
                            <div class="pstat-label">Churn Rate</div>
                            <div class="pstat-val" style="color:{val_accent};">{v['Churn']:.1f}%</div>
                        </div>
                        <div>
                            <div class="pstat-label">MRR at Risk</div>
                            <div class="pstat-val">{fmt_usd(v['Risk'])}</div>
                        </div>
                    </div>
                    <div class="persona-body">
                        <b>Populasi:</b> {int(v['N']):,} pelanggan ({v['N'] / len(FDF) * 100:.1f}%) | {delta:+.1f} pp vs baseline<br>
                        <b>Rata-rata:</b> tenure {v['Tenure']:.1f} bln, ${v['Monthly']:.2f}/bln, {v['AddOns']:.2f} add-on<br>
                        <b>Modus:</b> {html.escape(str(modes['Contract']))}, {html.escape(str(modes['InternetService']))}, {html.escape(str(modes['PaymentMethod']))}
                    </div>
                    <div class="persona-strat">
                        <b style="color:{val_accent};">Rekomendasi Strategi:</b> {html.escape(info['strategi'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_header("Perbandingan Profil Numerik & Sebaran 2D Antar Segmen")
    c1, c2 = st.columns(2)
    with c1:
        z_df = FDF[NUM_COLS].sub(NUM_MEANS).div(NUM_STDS).assign(Cluster=FDF["Cluster"]).groupby("Cluster").mean()
        orig_df = FDF.groupby("Cluster")[NUM_COLS].mean()
        fig = go.Figure()
        for c in show_order:
            z_vals = [float(z_df.loc[c, col]) for col in NUM_COLS]
            o_vals = [float(orig_df.loc[c, col]) for col in NUM_COLS]
            fig.add_trace(
                go.Scatter(
                    x=NUM_COLS,
                    y=z_vals,
                    mode="lines+markers",
                    name=LABEL[c],
                    line=dict(color=COLOR[c], width=3),
                    marker=dict(size=9, color="#FFFFFF", line=dict(color=COLOR[c], width=2.5)),
                    customdata=o_vals,
                    hovertemplate=(
                        f"<b>{LABEL[c]}</b><br>"
                        "Fitur: %{x}<br>"
                        "Rata-rata Z-Score: <b>%{y:+.3f} SD</b><br>"
                        "Rata-rata Satuan Asli: <b>%{customdata:,.2f}</b>"
                        "<extra></extra>"
                    ),
                )
            )
        fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
        fig.update_layout(title="Snake Plot: Profil Z-Score Fitur Numerik", xaxis_title="Fitur Numerik", yaxis_title="Rata-rata Z-Score (SD)")
        show(fig, 420, legend_top=True)

    with c2:
        samp = FDF.sample(min(len(FDF), 3000), random_state=42)
        fig = go.Figure()
        for c in show_order:
            sub_s = samp[samp["Cluster"] == c]
            if sub_s.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub_s["tenure"],
                    y=sub_s["MonthlyCharges"],
                    mode="markers",
                    name=LABEL[c],
                    marker=dict(size=6.5, opacity=0.68, color=COLOR[c], line=dict(color="rgba(15,23,42,0.22)", width=0.4)),
                    customdata=np.stack(
                        [
                            sub_s["customerID"],
                            sub_s["Contract"],
                            sub_s["InternetService"],
                            sub_s["Total_AddOns"],
                            sub_s["Churn"],
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        f"<b>{LABEL[c]}</b><br>"
                        "Customer ID: %{customdata[0]}<br>"
                        "Tenure: <b>%{x} bulan</b> | Tagihan: <b>$%{y:.2f}/bln</b><br>"
                        "Kontrak: %{customdata[1]} | Internet: %{customdata[2]}<br>"
                        "Add-Ons: %{customdata[3]} | Churn: <b>%{customdata[4]}</b>"
                        "<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            title=f"Sebaran 2D: tenure vs MonthlyCharges (Sampel {len(samp):,})",
            xaxis_title="Tenure (Bulan)",
            yaxis_title="Monthly Charges ($)",
        )
        show(fig, 420, legend_top=True)

    section_header("Validasi Eksternal: Tingkat Churn & Konsentrasi Revenue at Risk")
    vplot = valid.loc[show_order].reset_index()
    vplot["Segmen"] = vplot["Cluster"].map(LABEL)
    total_risk_filtered = float(vplot["Risk"].sum())
    vplot["Risk_Share"] = np.where(total_risk_filtered > 0, vplot["Risk"] / total_risk_filtered * 100, 0.0)
    vplot["Delta_BL"] = vplot["Churn"] - BASELINE

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(
            go.Bar(
                x=vplot["Segmen"],
                y=vplot["Churn"],
                marker=dict(color=[COLOR[c] for c in vplot["Cluster"]], line=dict(color="#0F172A", width=0.7)),
                text=vplot["Churn"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(color=TEXT_DARK, size=11),
                customdata=np.stack([vplot["N"], vplot["Delta_BL"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Churn Rate: <b>%{y:.2f}%</b><br>"
                    "Selisih vs Baseline: %{customdata[1]:+.2f} pp<br>"
                    "Ukuran Segmen: %{customdata[0]:,.0f} pelanggan"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_hline(
            y=BASELINE,
            line_dash="dash",
            line_color="#0F172A",
            annotation_text=f"Baseline {BASELINE:.1f}%",
            annotation_font=dict(color="#0F172A"),
        )
        fig.update_layout(
            title="Perbandingan Churn Rate (%) per Klaster",
            xaxis_title="",
            yaxis_title="Churn Rate (%)",
            yaxis_range=[0, max(float(vplot["Churn"].max()) * 1.24, 10)],
        )
        show(fig, 395, legend_top=False)

    with c2:
        fig = go.Figure(
            go.Bar(
                x=vplot["Segmen"],
                y=vplot["Risk"],
                marker=dict(color=[COLOR[c] for c in vplot["Cluster"]], line=dict(color="#0F172A", width=0.7)),
                text=vplot["Risk"].map(lambda v: f"${v:,.0f}"),
                textposition="outside",
                textfont=dict(color=TEXT_DARK, size=11),
                customdata=np.stack([vplot["MRR"], vplot["Risk_Share"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "MRR at Risk: <b>$%{y:,.2f}/bln</b><br>"
                    "Porsi dari Total Risk: <b>%{customdata[1]:.1f}%</b><br>"
                    "Total MRR Segmen: $%{customdata[0]:,.2f}/bln"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title="Konsentrasi Monthly Revenue at Risk ($) per Klaster",
            xaxis_title="",
            yaxis_title="USD / Bulan",
            yaxis_range=[0, max(float(vplot["Risk"].max()) * 1.24, 100)],
        )
        show(fig, 395, legend_top=False)

    section_header("Analisis Daya Tahan Pelanggan (Kaplan-Meier Survival Curve)")
    fig = go.Figure()
    surv_rows = []
    for c in show_order:
        d = FDF[FDF["Cluster"] == c]
        kmf = KaplanMeierFitter().fit(d["tenure"], event_observed=d["Churn_Flag"])
        sf, ci = kmf.survival_function_, kmf.confidence_interval_survival_function_
        t = sf.index.values
        rgb = tuple(int(COLOR[c][i : i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(
            go.Scatter(
                x=np.r_[t, t[::-1]],
                y=np.r_[ci.iloc[:, 1].values * 100, ci.iloc[:, 0].values[::-1] * 100],
                fill="toself",
                fillcolor=f"rgba{rgb + (0.14,)}",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                line_shape="hv",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=sf.iloc[:, 0].values * 100,
                mode="lines",
                line_shape="hv",
                line=dict(color=COLOR[c], width=3),
                name=LABEL[c],
                hovertemplate=f"<b>{LABEL[c]}</b>: %{{y:.1f}}% bertahan<extra></extra>",
            )
        )
        row = {"Segmen": LABEL[c]}
        row.update({f"Bulan {b}": float(kmf.predict(b)) if b <= d["tenure"].max() else np.nan for b in BULAN})
        med = kmf.median_survival_time_
        row["Median Survival"] = (
            f"Belum tercapai (maks {int(d['tenure'].max())} bln)" if np.isinf(med) else f"{med:.0f} bulan"
        )
        surv_rows.append(row)

    fig.update_layout(
        title="Peluang Tetap Berlangganan Sepanjang Tenure (Bulan)",
        xaxis_title="Tenure (Bulan)",
        yaxis_title="Survival Probability (%)",
        yaxis_range=[0, 105],
        hovermode="x unified",
    )
    show(fig, 440, legend_top=True)

    if FDF["Cluster"].nunique() >= 2:
        lr = multivariate_logrank_test(FDF["tenure"], FDF["Cluster"], FDF["Churn_Flag"])
        top_cluster = show_order[0]
        top_risk_share = float(vplot.loc[vplot["Cluster"] == top_cluster, "Risk_Share"].iloc[0])
        render_animated_kpis(
            [
                {
                    "label": "Multivariate Log-Rank Stat",
                    "target": round(float(lr.test_statistic), 2),
                    "decimals": 2,
                    "prefix": "",
                    "suffix": "",
                    "sub": f"Derajat bebas (df) = {lr.degrees_of_freedom} | Signifikan kuat",
                    "accent": "#EAB308",
                    "badge": "UJI SURVIVAL",
                },
                {
                    "label": "p-value Uji Log-Rank",
                    "target": None,
                    "fallback_text": "< 1e-300" if lr.p_value == 0 else f"{lr.p_value:.2e}",
                    "sub": "Kurva survival antar segmen berbeda nyata secara statistik",
                    "accent": "#0284C7",
                    "badge": "ALPHA = 0.05",
                },
                {
                    "label": "Konsentrasi Risk (Prioritas 1)",
                    "target": round(top_risk_share, 1),
                    "decimals": 1,
                    "prefix": "",
                    "suffix": "%",
                    "sub": f"Dari seluruh MRR berisiko berasal dari K{top_cluster}",
                    "accent": "#EA580C",
                    "badge": f"KLASTER K{top_cluster}",
                },
            ],
            height=152,
        )
    else:
        st.info("Uji Log-Rank memerlukan minimal dua segmen aktif pada filter.")

    surv_df = pd.DataFrame(surv_rows)
    st.dataframe(
        surv_df.style.format({f"Bulan {b}": "{:.1%}" for b in BULAN}, na_rep="- (di luar data)"),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Catatan metodologis: Karena `tenure` ikut menjadi fitur clustering, perbedaan ekstrem antara kelompok "
        "Pendatang Baru dan Loyalis bersifat sebagian struktural (selection/immortal time bias). Fokuskan analisis "
        "pada perbandingan segmen dengan rentang tenure sebanding. Sel bertanda '-' melebihi tenure maksimum klaster."
    )

    section_header("Daftar Target Retensi: Pelanggan Aktif pada Segmen Risiko Tertinggi")
    top = show_order[0]
    aktif = FDF[(FDF["Cluster"] == top) & (FDF["Churn"] == "No")]
    st.caption(
        f"Segmen {LABEL[top]} mencatat churn tertinggi. Berikut {len(aktif):,} pelanggan yang saat ini masih aktif "
        "dan menjadi target utama tim retensi (diurutkan dari tagihan bulanan tertinggi)."
    )
    kolom = [
        "customerID", "tenure", "MonthlyCharges", "Total_AddOns", "Contract",
        "InternetService", "TechSupport", "PaymentMethod", "AutoPay_Flag", "Tenure_Group",
    ]
    aktif = aktif[kolom].sort_values("MonthlyCharges", ascending=False)
    st.dataframe(aktif, width="stretch", hide_index=True, height=320)
    st.download_button(
        "Unduh Daftar Target Retensi (CSV)",
        aktif.to_csv(index=False).encode("utf-8"),
        file_name=f"pelanggan_aktif_berisiko_K{top}.csv",
        mime="text/csv",
    )

    next_transition(
        "KESIMPULAN TAHAP 03 -> LANJUT KE TAHAP 04",
        f"Segmen <b>{LABEL[top]}</b> menjadi pusat perhatian utama karena menyumbang porsi terbesar MRR berisiko dan "
        "menurun paling curam di 12 bulan pertama. Pada <b>Tahap 04</b>, kita menguji bagaimana profil pelanggan baru "
        "diklasifikasikan secara real-time memakai rumus Jarak Huang.",
    )


# ==============================================================================
# TAB 4: SIMULATOR JARAK HUANG (KLASIFIKASI REAL-TIME)
# ==============================================================================
with tab4:
    stage_intro(
        "TAHAP 04 : KALKULATOR JARAK HUANG & SIMULASI INTERVENSI SEGMEN",
        "Masukkan profil satu pelanggan baru pada panel kiri. Sistem menstandardisasi 3 fitur numerik memakai "
        "parameter populasi pelatihan, menghitung jarak gabungan <b>d(x, q) = Sum((z - q)^2) + gamma x Sum(delta)</b> "
        "ke setiap prototipe, dan menampilkan pemecahan jarak numerik (Abu-abu) vs kategorik (Kuning) secara transparan.",
    )

    left, right = st.columns([1, 1.55])
    opsi = {c: sorted(DF[c].unique()) for c in CAT_COLS}
    with left:
        section_header("Input Profil Pelanggan")
        internet = st.selectbox(
            "InternetService", opsi["InternetService"], index=opsi["InternetService"].index("Fiber optic")
        )
        tenure = st.slider("tenure (bulan)", 0, 72, 5)
        monthly = st.slider("MonthlyCharges ($)", 18.0, 120.0, 85.0, step=0.05)
        if internet == "No":
            st.slider(
                "Total_AddOns",
                0,
                6,
                0,
                disabled=True,
                key="addons_locked",
                help="Terkunci ke 0 karena layanan tambahan memerlukan paket internet.",
            )
            addons = 0
            st.caption("TERKUNCI: Total_AddOns bernilai 0 karena pelanggan tidak berlangganan internet.")
            if monthly > 30.0:
                st.warning("Catatan historis: pelanggan tanpa internet umumnya memiliki tagihan $18 sampai $27/bln.")
        else:
            addons = st.slider("Total_AddOns", 0, 6, 1, key="addons_free")

        a, b = st.columns(2)
        senior = a.selectbox("SeniorCitizen", opsi["SeniorCitizen"])
        partner = b.selectbox("Partner", opsi["Partner"])
        dependents = a.selectbox("Dependents", opsi["Dependents"])
        paperless = b.selectbox("PaperlessBilling", opsi["PaperlessBilling"], index=opsi["PaperlessBilling"].index("Yes"))
        contract = st.selectbox("Contract", opsi["Contract"], index=opsi["Contract"].index("Month-to-month"))
        payment = st.selectbox(
            "PaymentMethod", opsi["PaymentMethod"], index=opsi["PaymentMethod"].index("Electronic check")
        )
        gamma = st.slider(
            "Bobot Gamma Simulasi",
            0.0,
            3.0,
            float(ART["final_gamma"]),
            step=0.05,
            help="Default sama dengan gamma model final. Ubah untuk melihat pengaruh bobot fitur kategorik.",
        )
        st.caption(
            "Prototipe klaster tetap memakai hasil pelatihan model; slider ini mengubah bobot gamma pada "
            "perhitungan jarak titik baru terhadap tiap prototipe."
        )

    inp_num = {"tenure": tenure, "MonthlyCharges": monthly, "Total_AddOns": addons}
    inp_cat = {
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "InternetService": internet,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
    }
    x_num = np.array([inp_num[c] for c in NUM_COLS], dtype=float)
    x_z = (x_num - NUM_MEANS.values) / NUM_STDS.values
    x_cat = np.array([inp_cat[c] for c in CAT_COLS], dtype=str)

    mism = (CENT_CAT != x_cat).astype(int)
    mism_count = mism.sum(axis=1)
    d_num = ((CENT_Z - x_z) ** 2).sum(axis=1)
    d_cat = gamma * mism_count
    d_tot = d_num + d_cat
    win = int(np.argmin(d_tot))
    win_final = int(np.argmin(d_num + float(ART["final_gamma"]) * mism_count))
    info = PERSONA[win]
    hist_churn = DF.loc[DF["Cluster"] == win, "Churn_Flag"].mean() * 100

    with right:
        section_header("Hasil Klasifikasi & Pemecahan Jarak Huang")
        render_animated_kpis(
            [
                {
                    "label": "Jarak Total Terkecil",
                    "target": round(float(d_tot[win]), 4),
                    "decimals": 4,
                    "prefix": "",
                    "suffix": "",
                    "sub": f"Numerik {d_num[win]:.3f} + Kategorik {d_cat[win]:.3f}",
                    "accent": COLOR[win],
                    "badge": f"KLASTER K{win}",
                },
                {
                    "label": "Churn Historis Segmen",
                    "target": round(float(hist_churn), 1),
                    "decimals": 1,
                    "prefix": "",
                    "suffix": "%",
                    "sub": f"Baseline keseluruhan {BASELINE:.1f}%",
                    "accent": GOLD if hist_churn >= BASELINE else "#0284C7",
                    "badge": info["risiko"].upper(),
                },
                {
                    "label": "Ketidakcocokan Kategorik",
                    "target": int(mism_count[win]),
                    "decimals": 0,
                    "prefix": "",
                    "suffix": f" / {len(CAT_COLS)}",
                    "sub": f"Bobot kategori aktif: gamma = {gamma:.2f}",
                    "accent": GRAY_NEUTRAL,
                    "badge": "SUM(DELTA)",
                },
            ],
            height=152,
        )

        pill_text_win = "#0F172A" if COLOR[win] == GOLD else "#FFFFFF"
        val_acc_win = GOLD_DEEP if COLOR[win] == GOLD else COLOR[win]
        st.markdown(
            f"""
            <div class="persona-card" style="border-left: 6px solid {COLOR[win]}; margin-bottom: 14px;">
                <h4>Segmen Terdekat: K{win} | {html.escape(info['persona'])}</h4>
                <div class="persona-meta">
                    <span class="pill-tag" style="background:{COLOR[win]};color:{pill_text_win};">Prioritas {info['prioritas']}</span>
                    <span class="pill-sub">{html.escape(info['risiko'])}</span>
                </div>
                <div class="persona-body">
                    <b style="color:{val_acc_win};">Rekomendasi Aksi Marketing:</b> {html.escape(info['strategi'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if win != win_final:
            arah = "besar" if gamma > ART["final_gamma"] else "kecil"
            dominan = "kategorik" if gamma > ART["final_gamma"] else "numerik"
            st.warning(
                f"Pada gamma = {gamma:.2f}, segmen terdekat bergeser dari K{win_final} "
                f"(gamma model = {ART['final_gamma']}) ke K{win}. Bobot gamma yang lebih {arah} "
                f"membuat komponen {dominan} lebih dominan dalam penentuan klaster."
            )

        dist = pd.DataFrame(
            {
                "Cluster": list(range(len(d_tot))),
                "Segmen": [LABEL[c] for c in range(len(d_tot))],
                "Numerik": d_num,
                "Kategorik": d_cat,
                "Total": d_tot,
                "Mismatch": mism_count,
            }
        ).sort_values("Total", ascending=False)

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Numerik"],
                orientation="h",
                name="Komponen Numerik: Sum((z - q)^2)",
                marker=dict(color=GRAY_NEUTRAL, line=dict(color="#0F172A", width=0.6)),
                customdata=np.stack([dist["Total"], dist["Kategorik"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Komponen Numerik: <b>%{x:.4f}</b><br>"
                    "Komponen Kategorik: %{customdata[1]:.4f}<br>"
                    "Total Jarak Huang: <b>%{customdata[0]:.4f}</b>"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Kategorik"],
                orientation="h",
                name=f"Komponen Kategorik: gamma x Sum(delta) [gamma={gamma:.2f}]",
                marker=dict(color=GOLD, line=dict(color="#0F172A", width=0.6)),
                text=dist["Total"].map(lambda v: f"Total {v:.3f}"),
                textposition="outside",
                textfont=dict(color=TEXT_DARK, size=11),
                customdata=np.stack([dist["Total"], dist["Mismatch"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Komponen Kategorik: <b>%{x:.4f}</b><br>"
                    "Atribut Tidak Cocok: %{customdata[1]} dari 7<br>"
                    "Total Jarak Huang: <b>%{customdata[0]:.4f}</b>"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_xaxes(range=[0, max(float(d_tot.max()) * 1.28, 1.0)])
        fig.update_layout(
            barmode="stack",
            title="Perbandingan Jarak Huang ke Seluruh Prototipe (Semakin Pendek Semakin Dekat)",
            xaxis_title="Nilai Jarak Huang",
        )
        show(fig, 360, legend_top=True)

        t_cat, t_num = st.columns(2)
        with t_cat:
            tr = pd.DataFrame(
                {
                    "Atribut": CAT_COLS,
                    "Input": x_cat,
                    f"Prototipe K{win}": CENT_CAT[win],
                    "delta": mism[win],
                    "Status": np.where(mism[win] == 0, "COCOK (0)", "BERBEDA (1)"),
                }
            )
            st.markdown(f"**Rincian Atribut Kategorik terhadap Prototipe K{win}**")
            st.dataframe(tr, width="stretch", hide_index=True)

        with t_num:
            nz = pd.DataFrame(
                {
                    "Fitur": NUM_COLS,
                    "Input": x_num,
                    "z_input": x_z,
                    f"q_K{win} (asli)": CENT_Z[win] * NUM_STDS.values + NUM_MEANS.values,
                    "(z - q)^2": (x_z - CENT_Z[win]) ** 2,
                }
            )
            st.markdown(f"**Rincian Jarak Numerik terhadap Prototipe K{win}**")
            st.dataframe(
                nz.style.format({c: "{:.3f}" for c in nz.columns if c != "Fitur"}),
                width="stretch",
                hide_index=True,
            )


# ==============================================================================
# FOOTER CREDIT
# ==============================================================================
st.markdown(
    """
    <div class="footer-bar">
        <div><strong>Telco Customer Churn Intelligence</strong> | Tugas Mata Kuliah Data Mining, Departemen Statistika FSAD ITS</div>
        <div>Disusun oleh <strong>Baiq Bening Rahmadiani (5003241094)</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)
