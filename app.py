"""
Telco Customer Churn Intelligence | Segmentasi Data Campuran K-Prototypes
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


def make_app_favicon():
    """Buat favicon aplikasi bertema Hitam-Kuning Telco secara prosedural."""
    try:
        from PIL import Image, ImageDraw

        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            [2, 2, 61, 61], radius=16, fill=(18, 22, 32, 255), outline=(250, 204, 21, 255), width=3
        )
        draw.rounded_rectangle([14, 38, 22, 50], radius=3, fill=(148, 163, 184, 255))
        draw.rounded_rectangle([27, 27, 36, 50], radius=3, fill=(234, 179, 8, 255))
        draw.rounded_rectangle([41, 15, 50, 50], radius=3, fill=(250, 204, 21, 255))
        draw.ellipse([15, 14, 25, 24], fill=(250, 204, 21, 255))
        return img
    except Exception:
        return None


st.set_page_config(
    page_title="Telco Churn Intelligence | K-Prototypes",
    page_icon=make_app_favicon(),
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(markup: str):
    """
    Render HTML/CSS murni tanpa risiko Markdown menganggap baris berindentasi sebagai code block <div>.
    Memakai st.html() bila tersedia (Streamlit >= 1.33), fallback ke st.markdown bersih 1-baris.
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


# ==============================================================================
# LOGO SVG SINGLE-LINE (AMAN DARI BUG INDENTASI MARKDOWN)
# ==============================================================================
LOGO_SVG_HERO = (
    '<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="gGold" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#FEF08A"/><stop offset="50%" stop-color="#FACC15"/><stop offset="100%" stop-color="#CA8A04"/>'
    '</linearGradient>'
    '<linearGradient id="gDark" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#22293A"/><stop offset="100%" stop-color="#0C0F16"/>'
    '</linearGradient>'
    '</defs>'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#gDark)" stroke="url(#gGold)" stroke-width="2.4"/>'
    '<path d="M16 44L27 33L37 38L48 21" stroke="url(#gGold)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>'
    '<rect x="13" y="38" width="8" height="13" rx="3" fill="#94A3B8"/>'
    '<rect x="28" y="29" width="8" height="22" rx="3" fill="#EAB308"/>'
    '<rect x="43" y="18" width="8" height="33" rx="3" fill="url(#gGold)"/>'
    '<circle cx="17" cy="21" r="4.5" fill="url(#gGold)"/>'
    '<circle cx="17" cy="21" r="8.5" stroke="#FACC15" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.8"/>'
    '</svg>'
)

LOGO_SVG_SIDEBAR = (
    '<svg width="36" height="36" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="#1A202E" stroke="#FACC15" stroke-width="2.6"/>'
    '<rect x="14" y="38" width="8" height="13" rx="3" fill="#94A3B8"/>'
    '<rect x="28" y="28" width="8" height="23" rx="3" fill="#EAB308"/>'
    '<rect x="42" y="17" width="8" height="34" rx="3" fill="#FACC15"/>'
    '<circle cx="18" cy="20" r="4.5" fill="#FACC15"/>'
    '</svg>'
)

# ==============================================================================
# KONSTANTA & PALET WARNA KONSISTEN
# ==============================================================================
BASE = Path(__file__).parent
FILES = {
    "artefak": BASE / "telco_kproto_artefak.joblib",
    "data": BASE / "telco_clustered_data.csv",
    "k_eval": BASE / "telco_k_eval.csv",
    "gamma_eval": BASE / "telco_gamma_eval.csv",
}

TEXT_DARK = "#0F172A"
GOLD = "#EAB308"          # Kuning Telco pekat (tajam di latar terang)
GOLD_BRIGHT = "#FACC15"   # Kuning cerah (aksen di latar gelap)
GOLD_DEEP = "#A16207"
GRAY_NEUTRAL = "#64748B"  # Abu-abu netral konsisten (No / Baseline)

# Konsistensi warna global: Yes selalu Kuning, No selalu Abu-abu
BINARY_COLORS = {"Yes": GOLD, "No": GRAY_NEUTRAL}

# Variasi warna segmen terurut prioritas risiko
SEGMENT_PALETTE = [
    "#EAB308",  # Prioritas 1: Kuning Telco (Risiko Tertinggi)
    "#EA580C",  # Prioritas 2: Amber (Risiko Sedang)
    "#0284C7",  # Prioritas 3: Signal Blue (Risiko Rendah, MRR Besar)
    "#475569",  # Prioritas 4: Slate (Sangat Stabil)
    "#7C3AED",
    "#059669",
]

HEATMAP_GOLD_LIGHT = [
    [0.00, "#F1F5F9"],
    [0.32, "#FEF9C3"],
    [0.68, "#FDE047"],
    [1.00, "#EAB308"],
]

BULAN = [6, 12, 24, 36, 48, 60]
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ==============================================================================
# GLOBAL CSS (DIINJEKSI VIA render_html / st.html -> ANTI GAGAL!)
# ==============================================================================
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap');

    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Suasana luar gelap charcoal yang lembut (bukan hitam pekat) */
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #1D212B !important;
        background-image:
            radial-gradient(circle at 10% 0%, rgba(250, 204, 21, 0.13), transparent 36%),
            radial-gradient(circle at 90% 6%, rgba(234, 179, 8, 0.08), transparent 30%) !important;
    }

    [data-testid="stHeader"] {
        background: rgba(20, 24, 33, 0.86) !important;
        backdrop-filter: blur(10px);
    }

    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1360px !important;
    }

    /* ---------------- SIDEBAR GELAP + TEKS PUTIH TAJAM ---------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #11141C 0%, #171B26 100%) !important;
        border-right: 1px solid rgba(250, 204, 21, 0.24) !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small,
    [data-testid="stSidebar"] .stCaption {
        color: #E2E8F0 !important;
    }
    /* Dropdown di sidebar berlatar putih + teks gelap agar super jelas */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid rgba(250, 204, 21, 0.50) !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #0F172A !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #FEF08A !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] span {
        color: #0F172A !important;
        font-weight: 700 !important;
    }

    /* ---------------- ANIMASI SHINY & TRANSISI ---------------- */
    @keyframes shinySweep {
        0%   { transform: translateX(-150%) skewX(-24deg); opacity: 0; }
        16%  { opacity: 0.78; }
        50%  { transform: translateX(260%) skewX(-24deg); opacity: 0; }
        100% { transform: translateX(260%) skewX(-24deg); opacity: 0; }
    }
    @keyframes goldFlow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseDot {
        0%, 100% { box-shadow: 0 0 0 0 rgba(250, 204, 21, 0.75); }
        50%      { box-shadow: 0 0 0 7px rgba(250, 204, 21, 0); }
    }

    /* ---------------- HERO BANNER GELAP + SHINY ---------------- */
    .hero-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, #10131B 0%, #191E2B 60%, #27220E 100%);
        border: 1px solid rgba(250, 204, 21, 0.38);
        border-radius: 20px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.38);
        animation: fadeSlideUp 0.45s ease-out;
    }
    .hero-card::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 34%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(250, 204, 21, 0.14), transparent);
        animation: shinySweep 6s ease-in-out infinite;
        pointer-events: none;
    }
    .hero-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .hero-brand {
        display: flex;
        align-items: center;
        gap: 15px;
    }
    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #FDE047;
        margin-bottom: 4px;
    }
    .pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #FACC15;
        animation: pulseDot 2.2s infinite;
    }
    .hero-title {
        font-size: 1.82rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #FDE047 50%, #FACC15 76%, #FFFFFF 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: goldFlow 7s linear infinite;
    }
    .hero-credit {
        text-align: right;
        padding: 9px 15px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(250, 204, 21, 0.28);
    }
    .hero-credit-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-credit-nrp {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #FACC15;
        margin-top: 2px;
    }
    .hero-flow {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid rgba(148, 163, 184, 0.20);
        font-size: 0.77rem;
    }
    .flow-chip {
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: #E2E8F0;
        font-weight: 600;
    }
    .flow-chip.active {
        background: rgba(250, 204, 21, 0.18);
        border-color: #FACC15;
        color: #FEF08A;
    }
    .flow-chip b {
        color: #FACC15;
        font-family: 'JetBrains Mono', monospace;
    }
    .flow-arrow {
        color: #FACC15;
        font-weight: 800;
    }

    /* ---------------- TOMBOL NAVIGASI PIL MEMBULAT (KOMPATIBEL STREAMLIT 1.35 - 1.67+) ---------------- */
    div[data-testid="stButton"] button {
        border-radius: 999px !important;
        padding: 0.62rem 1rem !important;
        font-weight: 700 !important;
        font-size: 0.87rem !important;
        transition: all 0.22s ease !important;
    }
    /* Tombol Aktif (Primary): Kuning Telco + Teks Hitam */
    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    div[data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #FACC15 0%, #EAB308 100%) !important;
        color: #0F172A !important;
        border: 1.5px solid #FEF08A !important;
        box-shadow: 0 6px 18px rgba(250, 204, 21, 0.30) !important;
    }
    div[data-testid="stButton"] button[kind="primary"] p,
    div[data-testid="stButton"] button[kind="primary"] span,
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] span,
    div[data-testid="stButton"] button[data-testid="baseButton-primary"] p {
        color: #0F172A !important;
        font-weight: 800 !important;
    }
    /* Tombol Tidak Aktif (Secondary): Slate Gelap + Teks Putih */
    div[data-testid="stButton"] button[kind="secondary"],
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"] {
        background: #272D3C !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(226, 232, 240, 0.22) !important;
    }
    div[data-testid="stButton"] button[kind="secondary"] p,
    div[data-testid="stButton"] button[kind="secondary"] span,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] span,
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"] p {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover,
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"]:hover {
        background: #333B4E !important;
        border-color: #FACC15 !important;
        transform: translateY(-2px);
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover p {
        color: #FDE047 !important;
    }

    /* ---------------- WORKSPACE KONTEN TERANG (KEYED CONTAINER .st-key-main_workspace) ---------------- */
    .st-key-main_workspace,
    div[class*="st-key-main_workspace"],
    .st-key-empty_workspace,
    div[class*="st-key-empty_workspace"],
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #F5F6F8 !important;
        border: 1.5px solid rgba(250, 204, 21, 0.45) !important;
        border-radius: 22px !important;
        padding: 26px 30px 30px 30px !important;
        margin-top: 14px !important;
        box-shadow: 0 20px 44px rgba(0, 0, 0, 0.36) !important;
        color: #0F172A !important;
    }
    /* Cegah padding ganda bila wrapper lama ada di dalam st-key-main_workspace */
    .st-key-main_workspace div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        box-shadow: none !important;
        background: transparent !important;
    }
    /* Paksa seluruh teks native di dalam workspace terang berwarna gelap tajam */
    .st-key-main_workspace p,
    .st-key-main_workspace li,
    .st-key-main_workspace label,
    .st-key-main_workspace h1,
    .st-key-main_workspace h2,
    .st-key-main_workspace h3,
    .st-key-main_workspace h4,
    .st-key-main_workspace [data-testid="stWidgetLabel"] p,
    .st-key-main_workspace [data-testid="stRadio"] label p,
    .st-key-main_workspace [data-testid="stRadio"] div[role="radiogroup"] p {
        color: #0F172A !important;
    }
    .st-key-main_workspace .stCaption,
    .st-key-main_workspace .stCaption p {
        color: #475569 !important;
    }
    /* Pengecualian warna teks tombol di dalam workspace terang */
    .st-key-main_workspace div[data-testid="stButton"] button[kind="primary"] p,
    .st-key-main_workspace div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
        color: #0F172A !important;
    }
    .st-key-main_workspace div[data-testid="stButton"] button[kind="secondary"] p,
    .st-key-main_workspace div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] p {
        color: #F8FAFC !important;
    }
    .st-key-main_workspace .stDownloadButton button {
        background: #0F172A !important;
        border: 1.5px solid #EAB308 !important;
        border-radius: 999px !important;
        padding: 0.55rem 1.35rem !important;
    }
    .st-key-main_workspace .stDownloadButton button p,
    .st-key-main_workspace .stDownloadButton button span {
        color: #FACC15 !important;
        font-weight: 700 !important;
    }
    /* Bungkus grafik Plotly dalam sudut membulat rapi */
    .st-key-main_workspace [data-testid="stPlotlyChart"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        padding: 8px 8px 4px 8px !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05) !important;
    }

    /* ---------------- KOMPONEN RINGKAS DI DALAM WORKSPACE ---------------- */
    .stage-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F172A;
        border-radius: 14px;
        padding: 15px 20px;
        margin-bottom: 20px;
    }
    .stage-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 800;
        color: #A16207;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .bullet-list {
        margin: 0;
        padding-left: 18px;
        font-size: 0.88rem;
        line-height: 1.62;
        color: #1E293B;
    }
    .bullet-list li {
        margin-bottom: 3px;
        color: #1E293B !important;
    }

    .insight-strip {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #EAB308;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 10px 0 18px 0;
    }
    .insight-strip ul {
        margin: 0;
        padding-left: 18px;
        font-size: 0.84rem;
        line-height: 1.58;
        color: #1E293B;
    }

    .sec-head {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 26px 0 12px 0;
    }
    .sec-bar {
        width: 5px;
        height: 22px;
        border-radius: 4px;
        background: linear-gradient(180deg, #0F172A 0%, #EAB308 100%);
    }
    .sec-title {
        font-size: 1.08rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
    }

    /* Persona Cards (2x2 Lega + Efek Shiny) */
    .persona-card {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 16px;
        color: #0F172A;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
        transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .persona-card::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 40%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(250, 204, 21, 0.16), transparent);
        animation: shinySweep 7s ease-in-out infinite;
        pointer-events: none;
    }
    .persona-card:hover {
        transform: translateY(-3px);
        border-color: #EAB308;
        box-shadow: 0 12px 26px rgba(15, 23, 42, 0.12);
    }
    .persona-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 12px;
    }
    .persona-card h4 {
        margin: 0;
        font-size: 1.03rem;
        font-weight: 800;
        color: #0F172A;
    }
    .pill-tag {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .persona-stats {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-bottom: 12px;
        padding: 10px 12px;
        border-radius: 12px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
    }
    .pstat-label {
        font-size: 0.67rem;
        color: #64748B;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pstat-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.96rem;
        font-weight: 800;
        color: #0F172A;
    }
    .persona-bullets {
        margin: 0;
        padding-left: 17px;
        font-size: 0.84rem;
        line-height: 1.56;
        color: #334155;
    }
    .persona-bullets li {
        margin-bottom: 4px;
    }

    /* Sidebar dark chips */
    .side-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding-bottom: 12px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(250, 204, 21, 0.22);
    }
    .side-model-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        margin-top: 8px;
    }
    .side-chip {
        background: #1C2230;
        border: 1px solid rgba(250, 204, 21, 0.26);
        border-radius: 11px;
        padding: 9px 11px;
    }
    .side-chip-k {
        font-size: 0.66rem;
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
        background: #1C2230;
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 11px;
        padding: 10px 12px;
        margin-top: 8px;
        font-size: 0.78rem;
    }
    .legend-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin: 5px 0;
        color: #F1F5F9;
    }
    .swatch {
        width: 11px;
        height: 11px;
        border-radius: 3px;
        display: inline-block;
        flex-shrink: 0;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        margin-top: 14px;
    }

    .footer-bar {
        margin-top: 22px;
        padding: 14px 4px 0 4px;
        border-top: 1px solid rgba(250, 204, 21, 0.24);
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
    """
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
# STATE NAVIGASI ALUR 4 TAHAP
# ==============================================================================
STAGES = [
    ("01 | Diagnosis & EDA", "01", "Audit & EDA"),
    ("02 | Kalibrasi Model", "02", "Kalibrasi K-Prototypes"),
    ("03 | Segmen & Survival", "03", "Segmen & Survival"),
    ("04 | Simulator Jarak", "04", "Simulator Jarak Huang"),
]
if "active_stage" not in st.session_state:
    st.session_state["active_stage"] = 0


def set_stage(idx: int):
    st.session_state["active_stage"] = idx


# ==============================================================================
# HELPER UI RINGKAS, SHINY KPI & PLOTLY
# ==============================================================================
def workspace_container(key_name: str = "main_workspace"):
    """Buat wadah konten terang dengan class CSS .st-key-<key_name> (Streamlit >= 1.39)."""
    try:
        return st.container(border=True, key=key_name)
    except TypeError:
        return st.container(border=True)


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}"


def section_header(title: str):
    render_html(
        f'<div class="sec-head"><div class="sec-bar"></div><div class="sec-title">{html.escape(title)}</div></div>'
    )


def stage_bullets(kicker: str, bullets: list):
    items = "".join(f"<li>{b}</li>" for b in bullets)
    render_html(
        f'<div class="stage-box"><div class="stage-kicker">{html.escape(kicker)}</div><ul class="bullet-list">{items}</ul></div>'
    )


def insight_bullets(bullets: list):
    items = "".join(f"<li>{b}</li>" for b in bullets)
    render_html(f'<div class="insight-strip"><ul>{items}</ul></div>')


def shorten_strategy(strategy_text: str) -> str:
    parts = [p.strip() for p in strategy_text.split(".") if p.strip()]
    if len(parts) <= 2:
        return strategy_text
    return ". ".join(parts[:2]) + "."


def render_animated_kpis(cards_data: list, height: int = 158):
    """Render KPI Card terang dengan aksen Hitam-Kuning, efek shiny, dan animasi angka count-up."""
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
        gap: 16px;
      }}
      @media (max-width: 780px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      .kpi-card {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(160deg, #FFFFFF 0%, #FFFDF5 100%);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        opacity: 0;
        transform: translateY(10px);
        animation: cardIn 0.5s ease forwards;
      }}
      .kpi-card:hover {{
        transform: translateY(-4px);
        border-color: #EAB308;
        box-shadow: 0 14px 28px rgba(15, 23, 42, 0.13), 0 0 0 2px rgba(250, 204, 21, 0.26);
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
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
      }}
      .kpi-pill {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.64rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 999px;
        background: #0F172A;
        color: #FACC15;
        white-space: nowrap;
      }}
      .kpi-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.82rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.15;
        color: #0F172A;
        margin-bottom: 7px;
      }}
      .kpi-sub {{
        font-size: 0.78rem;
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
            const duration = 900 + idx * 140;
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
    """Render grafik Plotly berlatar putih bersih, teks gelap tajam, dan hover detail Hitam-Kuning."""
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_DARK),
        title=dict(font=dict(size=14, color=TEXT_DARK), x=0.02, xanchor="left"),
        margin=dict(l=20, r=20, t=58, b=26),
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
                bgcolor="rgba(255,255,255,0.85)",
                font=dict(size=11, color="#0F172A"),
            )
        )
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


def render_step_footer(prev_idx, next_idx, summary_text: str):
    """Bilah navigasi interaktif antar-tahap di bagian bawah workspace."""
    st.divider()
    c_txt, c_btn = st.columns([2.4, 1], vertical_alignment="center")
    with c_txt:
        st.markdown(f"**Ringkasan alur:** {summary_text}")
    with c_btn:
        b1, b2 = st.columns(2)
        if prev_idx is not None:
            b1.button(
                "Sebelumnya",
                key=f"prev_{st.session_state['active_stage']}",
                type="secondary",
                use_container_width=True,
                on_click=set_stage,
                args=(prev_idx,),
            )
        if next_idx is not None:
            b2.button(
                f"Tahap 0{next_idx + 1} ->",
                key=f"next_{st.session_state['active_stage']}",
                type="primary",
                use_container_width=True,
                on_click=set_stage,
                args=(next_idx,),
            )


# ==============================================================================
# SIDEBAR: BRAND LOGO, FILTER, PARAMETER MODEL & LEGENDA WARNA
# ==============================================================================
with st.sidebar:
    render_html(
        f"""
        <div class="side-brand">
            {LOGO_SVG_SIDEBAR}
            <div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.66rem;color:#FACC15;letter-spacing:0.10em;font-weight:700;">TELCO INTEL</div>
                <div style="font-size:1.02rem;font-weight:800;color:#FFFFFF;line-height:1.2;">K-Prototypes Lab</div>
            </div>
        </div>
        """
    )

    f_contract = st.multiselect("Tipe Kontrak", sorted(DF["Contract"].unique()), default=sorted(DF["Contract"].unique()))
    f_internet = st.multiselect(
        "Layanan Internet", sorted(DF["InternetService"].unique()), default=sorted(DF["InternetService"].unique())
    )
    f_senior = st.multiselect("Senior Citizen", ["No", "Yes"], default=["No", "Yes"])
    f_segmen = st.multiselect("Segmen Klaster", [LABEL[c] for c in ORDER], default=[LABEL[c] for c in ORDER])

    FDF = DF[
        DF["Contract"].isin(f_contract)
        & DF["InternetService"].isin(f_internet)
        & DF["SeniorCitizen"].isin(f_senior)
        & DF["Segmen"].isin(f_segmen)
    ]

    render_html(
        f"""
        <div class="side-chip" style="margin-top:8px;">
            <div class="side-chip-k">Populasi Tampil</div>
            <div class="side-chip-v" style="font-size:1.14rem;">{len(FDF):,} <span style="font-size:0.75rem;color:#CBD5E1;">/ {len(DF):,} ({len(FDF)/len(DF)*100:.1f}%)</span></div>
        </div>
        """
    )
    st.caption("Berlaku untuk Tahap 01 dan Tahap 03.")

    st.divider()
    render_html(
        f"""
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.70rem;color:#FACC15;letter-spacing:0.08em;font-weight:700;">MODEL AKTIF</div>
        <div class="side-model-grid">
            <div class="side-chip"><div class="side-chip-k">Klaster (k)</div><div class="side-chip-v">{ART['final_k']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Gamma</div><div class="side-chip-v">{ART['final_gamma']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Init</div><div class="side-chip-v">{ART['final_init']}</div></div>
            <div class="side-chip"><div class="side-chip-k">Silhouette</div><div class="side-chip-v">{ART['final_silhouette']:.4f}</div></div>
        </div>
        <div class="side-chip" style="margin-top:8px;">
            <div class="side-chip-k">Cost Total (Huang)</div>
            <div class="side-chip-v">{ART['final_cost']:,.2f}</div>
        </div>
        """
    )

    st.divider()
    render_html(
        """
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.70rem;color:#FACC15;letter-spacing:0.08em;font-weight:700;">STANDAR WARNA</div>
        <div class="legend-card">
            <div class="legend-row"><span class="swatch" style="background:#EAB308;"></span><span><b>Yes / Prioritas 1</b> (Kuning)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#64748B;"></span><span><b>No / Baseline</b> (Abu-abu)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#EA580C;"></span><span><b>Prioritas 2</b> (Amber)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#0284C7;"></span><span><b>Prioritas 3</b> (Biru)</span></div>
        </div>
        """
    )

    st.divider()
    render_html(
        """
        <div style="font-size:0.75rem;color:#CBD5E1;line-height:1.55;">
            <div style="color:#FACC15;font-weight:700;">Tugas Mata Kuliah Data Mining</div>
            <div>Departemen Statistika, FSAD ITS</div>
            <div style="margin-top:6px;color:#FFFFFF;font-weight:700;">Baiq Bening Rahmadiani</div>
            <div style="font-family:'JetBrains Mono',monospace;color:#FDE047;">NRP 5003241094</div>
        </div>
        """
    )

if FDF.empty:
    with workspace_container("empty_workspace"):
        st.warning("Tidak ada pelanggan sesuai kombinasi filter. Longgarkan filter pada panel samping.")
    st.stop()


# ==============================================================================
# HERO BANNER + NAVIGASI PIL MEMBULAT (4 TAHAP INTERAKTIF)
# ==============================================================================
active_idx = st.session_state["active_stage"]
flow_pills = []
for idx, (_, num, short_name) in enumerate(STAGES):
    cls = "flow-chip active" if idx == active_idx else "flow-chip"
    flow_pills.append(f'<span class="{cls}"><b>{num}</b> {short_name}</span>')
flow_html = '<span class="flow-arrow">&rarr;</span>'.join(flow_pills)

render_html(
    f"""
    <div class="hero-card">
        <div class="hero-row">
            <div class="hero-brand">
                {LOGO_SVG_HERO}
                <div>
                    <div class="hero-kicker"><span class="pulse-dot"></span><span>Tugas Mata Kuliah Data Mining | Departemen Statistika ITS</span></div>
                    <h1 class="hero-title">Telco Customer Churn Intelligence</h1>
                </div>
            </div>
            <div class="hero-credit">
                <div class="hero-credit-name">Baiq Bening Rahmadiani</div>
                <div class="hero-credit-nrp">NRP 5003241094</div>
            </div>
        </div>
        <div class="hero-flow">{flow_html}</div>
    </div>
    """
)

nav_cols = st.columns(4, gap="small")
for idx, (label_btn, _, _) in enumerate(STAGES):
    nav_cols[idx].button(
        label_btn,
        key=f"nav_stage_{idx}",
        type="primary" if idx == active_idx else "secondary",
        use_container_width=True,
        on_click=set_stage,
        args=(idx,),
    )


# ==============================================================================
# WORKSPACE TERANG (st.container(border=True) -> SEMUA TEKS GELAP TAJAM!)
# ==============================================================================
with workspace_container("main_workspace"):

    # ------------------------------------------------------------------ TAHAP 01
    if active_idx == 0:
        stage_bullets(
            "TAHAP 01 : DIAGNOSIS SKALA CHURN & POLA DATA CAMPURAN",
            [
                "<b>Tujuan:</b> Mengukur kebocoran pendapatan bulanan (MRR) dan memetakan pemicu churn sebelum klastering.",
                "<b>Prinsip Unsupervised:</b> Label <b>Churn</b> tidak masuk ke model K-Prototypes; hanya untuk validasi eksternal.",
                "<b>Kode Warna:</b> <b>Kuning</b> = <b>Yes / Churn</b>, <b>Abu-abu</b> = <b>No / Bertahan</b>.",
            ],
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
                    "sub": f"{int(FDF['Churn_Flag'].sum()):,} pelanggan berstatus churn",
                    "accent": "#0F172A",
                    "badge": "POPULASI",
                },
                {
                    "label": "Tingkat Churn",
                    "target": round(float(churn_rate), 2),
                    "decimals": 2,
                    "prefix": "",
                    "suffix": "%",
                    "sub": f"{delta_bl:+.2f} pp vs baseline {BASELINE:.2f}%",
                    "accent": "#EAB308",
                    "badge": "CHURN = YES",
                },
                {
                    "label": "Revenue at Risk / Bln",
                    "target": round(float(risk), 2),
                    "decimals": 2,
                    "prefix": "$",
                    "suffix": "",
                    "sub": f"{risk_pct:.2f}% dari total MRR {fmt_usd(mrr)}",
                    "accent": "#EA580C",
                    "badge": "MRR RISK",
                },
                {
                    "label": "Avg Tagihan (Churn)",
                    "target": round(float(avg_yes), 2) if pd.notna(avg_yes) else None,
                    "fallback_text": "-",
                    "decimals": 2,
                    "prefix": "$",
                    "suffix": "",
                    "sub": f"vs {fmt_usd(avg_no)} (bertahan)" if pd.notna(avg_no) else "-",
                    "accent": "#0284C7",
                    "badge": "PER BULAN",
                },
            ],
            height=158,
        )

        section_header("Simpson's Paradox pada Jumlah Add-Ons")
        mode = st.radio("Cakupan populasi:", ["Khusus Pelanggan Internet", "Semua Pelanggan"], horizontal=True)
        base = FDF[FDF["InternetService"] != "No"] if mode == "Khusus Pelanggan Internet" else FDF
        if base.empty:
            st.info("Tidak ada pelanggan internet pada filter aktif.")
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
                        "Churn Rate: <b>%{y:.2f}%</b><br>"
                        "Churn: %{customdata[1]:,.0f} / %{customdata[0]:,.0f} pelanggan<br>"
                        "Avg Tagihan: $%{customdata[2]:,.2f}/bln"
                        "<extra></extra>"
                    ),
                )
            )
            fig.update_layout(
                title=f"Churn Rate per Jumlah Add-Ons ({mode})",
                xaxis_title="Total_AddOns (0 sampai 6)",
                yaxis_title="Churn Rate (%)",
                yaxis_range=[0, max(float(sp["Churn"].max()) * 1.18, 10)],
            )
            fig.update_xaxes(dtick=1)
            show(fig, 355, legend_top=False)

            no_net = DF[DF["InternetService"] == "No"]
            insight_bullets(
                [
                    f"<b>Data gabungan bias:</b> 0 add-on tampak aman (21,4%) karena campur {len(no_net):,} pelanggan tanpa internet (churn {no_net['Churn_Flag'].mean() * 100:.1f}%).",
                    "<b>Khusus internet:</b> 0 add-on justru paling rawan (<b>52,2%</b>) dan turun konsisten ke <b>5,3%</b> pada 6 add-on.",
                ]
            )

        section_header("Dua Hotspot Retensi Utama")
        c1, c2 = st.columns([1.35, 1], gap="large")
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
                        "Populasi: %{customdata[0]:,.0f} orang<br>"
                        "MRR at Risk: $%{customdata[1]:,.2f}/bln"
                        "<extra></extra>"
                    ),
                    colorbar=dict(title="Churn (%)", tickfont=dict(color="#1E293B")),
                )
            )
            fig.update_layout(title="Hotspot 1: Contract vs PaymentMethod")
            show(fig, 370, legend_top=False)

        with c2:
            it = (
                FDF[FDF["InternetService"] != "No"]
                .groupby(["InternetService", "TechSupport"])
                .agg(Churn_Rate=("Churn_Flag", "mean"), Jumlah=("Churn_Flag", "size"), Churn_N=("Churn_Flag", "sum"))
                .reset_index()
            )
            if it.empty:
                st.info("Tidak ada pelanggan internet pada filter aktif.")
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
                                "Churn: %{customdata[1]:,.0f} / %{customdata[0]:,.0f} orang"
                                "<extra></extra>"
                            ),
                        )
                    )
                fig.update_layout(
                    barmode="group",
                    title="Hotspot 2: InternetService vs TechSupport",
                    xaxis_title="InternetService",
                    yaxis_title="Churn Rate (%)",
                    yaxis_range=[0, max(float(it["Churn_Rate"].max()) * 1.22, 10)],
                )
                show(fig, 370, legend_top=True)

        with st.expander("Lihat Distribusi 3 Fitur Numerik & Ringkasan Audit 10 Fitur"):
            cols = st.columns(3, gap="medium")
            for col, var in zip(cols, NUM_COLS):
                with col:
                    fig = go.Figure()
                    for status in ["No", "Yes"]:
                        sub_vals = FDF.loc[FDF["Churn"] == status, var]
                        xbins = dict(start=-0.5, end=6.5, size=1) if var == "Total_AddOns" else None
                        unit = "" if var == "Total_AddOns" else (" bln" if var == "tenure" else " USD")
                        fig.add_trace(
                            go.Histogram(
                                x=sub_vals,
                                name=f"Churn: {status}",
                                histnorm="percent",
                                opacity=0.72 if status == "Yes" else 0.55,
                                marker=dict(color=BINARY_COLORS[status], line=dict(color="#0F172A", width=0.4)),
                                xbins=xbins,
                                nbinsx=None if var == "Total_AddOns" else 26,
                                hovertemplate=f"<b>{var}: %{{x}}{unit}</b><br>Churn = <b>{status}</b><br>Proporsi: <b>%{{y:.2f}}%</b><extra></extra>",
                            )
                        )
                    fig.update_layout(barmode="overlay", title=var, xaxis_title=var, yaxis_title="%")
                    if var == "Total_AddOns":
                        fig.update_xaxes(dtick=1)
                    show(fig, 285, legend_top=True)

            st.markdown(
                f"""
**Ringkasan Audit & Seleksi Fitur (10 Fitur Inti)**
- **Data Cleaning:** 7.043 baris, 0 duplikat `customerID`, 11 spasi kosong di `TotalCharges` (`tenure = 0`) diisi `0`.
- **3 Numerik (z-score `ddof=0`):** `{', '.join(NUM_COLS)}`
- **7 Kategorik:** `{', '.join(CAT_COLS)}`
- **Dikeluarkan:** `customerID` (ID), `Churn` (validasi eksternal), `TotalCharges` ($r = 0,9996$), `gender` (50:50), `PhoneService` (90,3% Yes), `MultipleLines` (redundan), 6 add-on (diringkas ke `Total_AddOns`), `Charge_Shock_Ratio` (tanpa daya pembeda).
"""
            )

        render_step_footer(
            None,
            1,
            "Hotspot churn terkumpul pada kontrak bulanan, Electronic check, dan Fiber optic tanpa TechSupport. Lanjut kalibrasi parameter K-Prototypes.",
        )

    # ------------------------------------------------------------------ TAHAP 02
    elif active_idx == 1:
        fk = ART["final_k"]
        stage_bullets(
            "TAHAP 02 : PENENTUAN PARAMETER OPTIMAL K-PROTOTYPES",
            [
                "<b>Pemilihan k:</b> Gabungan Elbow Curve (Cost), Gower Silhouette (sampel n = 2.000), dan parsimoni bisnis.",
                "<b>Uji Gamma:</b> Mengukur stabilitas klaster saat bobot kategorik diubah dari 0,25 hingga 2,0.",
                "<b>Inisialisasi:</b> Membandingkan stabilitas hasil metode <b>Cao</b> vs <b>Huang</b>.",
            ],
        )

        section_header("Eksperimen 1: Elbow Curve vs Gower Silhouette (k = 2 sampai 6)")
        c1, c2 = st.columns(2, gap="large")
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
                        "<b>k = %{x}</b><br>"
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
                    ax=46,
                    ay=-40,
                    bgcolor="#0F172A",
                    bordercolor=GOLD_BRIGHT,
                    font=dict(color=GOLD_BRIGHT, size=11),
                )
            fig.update_layout(title="Elbow Curve (Total Cost)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Cost")
            fig.update_xaxes(dtick=1)
            show(fig, 365, legend_top=False)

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
                        "<b>k = %{x}</b><br>"
                        "Gower Silhouette: <b>%{y:.4f}</b><br>"
                        "Klaster Terkecil: %{customdata[0]:.2f}%<br>"
                        "Rentang Churn: %{customdata[1]:.2f} pp"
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
                    ax=46,
                    ay=40,
                    bgcolor="#0F172A",
                    bordercolor=GOLD_BRIGHT,
                    font=dict(color=GOLD_BRIGHT, size=11),
                )
            fig.update_layout(title="Gower Silhouette (n = 2.000)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Silhouette")
            fig.update_xaxes(dtick=1)
            show(fig, 365, legend_top=False)

        insight_bullets(
            [
                "<b>Siku Elbow di k = 4:</b> Penurunan cost melandai dari 12,8% (k = 4) menjadi 8,7% (k = 5).",
                "<b>Parsimoni bisnis:</b> Meski silhouette k = 5 sedikit lebih tinggi (0,1896 vs 0,1736), k = 4 membentuk 4 kuadran aksi yang lebih bersih.",
            ]
        )

        section_header(f"Eksperimen 2: Sensitivitas Gamma (k = {fk}, Init Cao)")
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
                    "<b>Gamma: %{x}</b><br>"
                    "Rentang Churn: <b>%{y:.2f} pp</b><br>"
                    "Min - Max: %{customdata[0]:.2f}% s.d. %{customdata[1]:.2f}%<br>"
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
                    "<b>Gamma: %{x}</b><br>"
                    "Gower Silhouette: <b>%{y:.4f}</b><br>"
                    "Total Cost: %{customdata:,.2f}"
                    "<extra></extra>"
                ),
            ),
            secondary_y=True,
        )
        fig.update_yaxes(title_text="Rentang Churn (pp)", secondary_y=False, range=[0, float(gcao["Churn_Spread_%"].max()) * 1.24])
        fig.update_yaxes(title_text="Gower Silhouette", secondary_y=True)
        fig.update_layout(title="Stabilitas Rentang Churn vs Gower Silhouette", xaxis_title="Bobot Gamma")
        show(fig, 380, legend_top=True)

        init_tbl = G_EVAL[G_EVAL["gamma"] == 0.5][
            ["init", "Cost", "Gower_Silhouette", "Churn_Min_%", "Churn_Max_%", "Churn_Spread_%", "Min_Cluster_Pct"]
        ]
        d_cost = abs(init_tbl["Cost"].diff().iloc[-1]) if len(init_tbl) == 2 else 0.0
        insight_bullets(
            [
                "<b>Gamma = 0,5 optimal:</b> Rentang churn stabil (43,6 hingga 44,3 pp); kenaikan silhouette mengikuti bobot 7/10 kategorik pada Gower.",
                f"<b>Cao vs Huang identik:</b> Selisih cost hanya <b>{d_cost:,.4f}</b> dengan silhouette sama; Cao dipilih karena deterministik.",
            ]
        )

        with st.expander("Lihat Tabel Lengkap Evaluasi k dan Cao vs Huang"):
            st.markdown("**Tabel Evaluasi k = 2 sampai 6**")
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
            st.markdown("**Perbandingan Inisialisasi Cao vs Huang (gamma = 0,5)**")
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

        render_step_footer(
            0,
            2,
            f"Konfigurasi final terkunci pada k = {fk}, gamma = {ART['final_gamma']}, init = {ART['final_init']}. Lanjut melihat profil 4 persona & survival.",
        )

    # ------------------------------------------------------------------ TAHAP 03
    elif active_idx == 2:
        stage_bullets(
            "TAHAP 03 : PROFIL 4 PERSONA, DAMPAK REVENUE & DAYA TAHAN",
            [
                "<b>Validasi Eksternal:</b> Klaster diurutkan dari risiko churn tertinggi (<b>Prioritas 1 - Kuning</b>) ke paling stabil.",
                "<b>Dimensi Waktu:</b> Kurva <b>Kaplan-Meier</b> menunjukkan bulan kritis penurunan retensi tiap segmen.",
                "<b>Aksi Langsung:</b> Daftar pelanggan aktif berisiko tinggi tersedia untuk diunduh dalam format CSV.",
            ],
        )

        if len(FDF) < len(DF):
            st.info("Filter panel samping aktif: metrik mencerminkan subpopulasi terfilter, label persona merujuk model penuh.")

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

        section_header("Kartu Persona Klaster (Layout 2x2)")
        for row_start in range(0, len(show_order), 2):
            row_items = show_order[row_start : row_start + 2]
            cols = st.columns(len(row_items), gap="large")
            for col, c in zip(cols, row_items):
                info, v = PERSONA[c], valid.loc[c]
                modes = FDF[FDF["Cluster"] == c][CAT_COLS].mode().iloc[0]
                delta = v["Churn"] - BASELINE
                pill_text = "#0F172A" if COLOR[c] == GOLD else "#FFFFFF"
                val_acc = GOLD_DEEP if COLOR[c] == GOLD else COLOR[c]
                with col:
                    render_html(
                        f"""
                        <div class="persona-card" style="border-top: 5px solid {COLOR[c]};">
                            <div class="persona-top">
                                <h4>K{c} | {html.escape(info['persona'])}</h4>
                                <span class="pill-tag" style="background:{COLOR[c]};color:{pill_text};">Prioritas {info['prioritas']}</span>
                            </div>
                            <div class="persona-stats">
                                <div>
                                    <div class="pstat-label">Churn Rate</div>
                                    <div class="pstat-val" style="color:{val_acc};">{v['Churn']:.1f}%</div>
                                </div>
                                <div>
                                    <div class="pstat-label">MRR at Risk</div>
                                    <div class="pstat-val">{fmt_usd(v['Risk'])}</div>
                                </div>
                                <div>
                                    <div class="pstat-label">Populasi</div>
                                    <div class="pstat-val">{int(v['N']):,} <span style="font-size:0.74rem;color:#64748B;">({v['N']/len(FDF)*100:.0f}%)</span></div>
                                </div>
                            </div>
                            <ul class="persona-bullets">
                                <li><b>Profil Numerik:</b> tenure {v['Tenure']:.1f} bln, tagihan ${v['Monthly']:.2f}/bln, {v['AddOns']:.1f} add-on ({delta:+.1f} pp vs baseline).</li>
                                <li><b>Modus Dominan:</b> {html.escape(str(modes['Contract']))} | {html.escape(str(modes['InternetService']))} | {html.escape(str(modes['PaymentMethod']))}.</li>
                                <li><b>Fokus Aksi:</b> {html.escape(shorten_strategy(info['strategi']))}</li>
                            </ul>
                        </div>
                        """
                    )

        section_header("Validasi Eksternal: Churn Rate & Konsentrasi MRR at Risk")
        vplot = valid.loc[show_order].reset_index()
        vplot["Segmen"] = vplot["Cluster"].map(LABEL)
        total_risk_filtered = float(vplot["Risk"].sum())
        vplot["Risk_Share"] = np.where(total_risk_filtered > 0, vplot["Risk"] / total_risk_filtered * 100, 0.0)
        vplot["Delta_BL"] = vplot["Churn"] - BASELINE

        c1, c2 = st.columns(2, gap="large")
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
                        "Vs Baseline: %{customdata[1]:+.2f} pp<br>"
                        "Populasi: %{customdata[0]:,.0f} pelanggan"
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
                title="Churn Rate (%) per Segmen",
                xaxis_title="",
                yaxis_title="Churn Rate (%)",
                yaxis_range=[0, max(float(vplot["Churn"].max()) * 1.24, 10)],
            )
            show(fig, 375, legend_top=False)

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
                        "Porsi Risk: <b>%{customdata[1]:.1f}%</b><br>"
                        "Total MRR: $%{customdata[0]:,.2f}/bln"
                        "<extra></extra>"
                    ),
                )
            )
            fig.update_layout(
                title="Monthly Revenue at Risk ($) per Segmen",
                xaxis_title="",
                yaxis_title="USD / Bulan",
                yaxis_range=[0, max(float(vplot["Risk"].max()) * 1.24, 100)],
            )
            show(fig, 375, legend_top=False)

        section_header("Kurva Daya Tahan Kaplan-Meier Antar Segmen")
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
            title="Peluang Bertahan Pelanggan (%) Sepanjang Tenure",
            xaxis_title="Tenure (Bulan)",
            yaxis_title="Survival Probability (%)",
            yaxis_range=[0, 105],
            hovermode="x unified",
        )
        show(fig, 415, legend_top=True)

        if FDF["Cluster"].nunique() >= 2:
            lr = multivariate_logrank_test(FDF["tenure"], FDF["Cluster"], FDF["Churn_Flag"])
            top_cluster = show_order[0]
            top_risk_share = float(vplot.loc[vplot["Cluster"] == top_cluster, "Risk_Share"].iloc[0])
            render_animated_kpis(
                [
                    {
                        "label": "Log-Rank Statistic",
                        "target": round(float(lr.test_statistic), 2),
                        "decimals": 2,
                        "prefix": "",
                        "suffix": "",
                        "sub": f"df = {lr.degrees_of_freedom} | Perbedaan signifikan",
                        "accent": "#EAB308",
                        "badge": "SURVIVAL",
                    },
                    {
                        "label": "p-value Log-Rank",
                        "target": None,
                        "fallback_text": "< 1e-300" if lr.p_value == 0 else f"{lr.p_value:.2e}",
                        "sub": "Kurva antar klaster berbeda nyata (alpha = 0,05)",
                        "accent": "#0284C7",
                        "badge": "SIGNIFIKAN",
                    },
                    {
                        "label": "Porsi Risk Prioritas 1",
                        "target": round(top_risk_share, 1),
                        "decimals": 1,
                        "prefix": "",
                        "suffix": "%",
                        "sub": f"Dari total MRR berisiko berasal dari K{top_cluster}",
                        "accent": "#EA580C",
                        "badge": f"KLASTER K{top_cluster}",
                    },
                ],
                height=150,
            )

        insight_bullets(
            [
                "<b>Periode kritis:</b> Segmen Prioritas 1 anjlok paling curam (median survival 29 bulan; ~30% pergi di 12 bulan pertama).",
                "<b>Catatan bias:</b> Karena <code>tenure</code> masuk fitur clustering, bandingkan segmen pada rentang tenure setara (mis. antar Pendatang Baru).",
            ]
        )

        with st.expander("Lihat Snake Plot, Scatter 2D & Tabel Milestone Survival"):
            c1, c2 = st.columns(2, gap="large")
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
                                "Z-Score: <b>%{y:+.3f} SD</b><br>"
                                "Rata-rata Asli: <b>%{customdata:,.2f}</b>"
                                "<extra></extra>"
                            ),
                        )
                    )
                fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
                fig.update_layout(title="Snake Plot (Z-Score Numerik)", xaxis_title="Fitur", yaxis_title="Z-Score (SD)")
                show(fig, 375, legend_top=True)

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
                            marker=dict(size=6, opacity=0.65, color=COLOR[c], line=dict(color="rgba(15,23,42,0.22)", width=0.4)),
                            customdata=np.stack(
                                [sub_s["customerID"], sub_s["Contract"], sub_s["InternetService"], sub_s["Churn"]],
                                axis=-1,
                            ),
                            hovertemplate=(
                                f"<b>{LABEL[c]}</b><br>"
                                "ID: %{customdata[0]}<br>"
                                "Tenure: <b>%{x} bln</b> | Tagihan: <b>$%{y:.2f}</b><br>"
                                "%{customdata[1]} | %{customdata[2]} | Churn: <b>%{customdata[3]}</b>"
                                "<extra></extra>"
                            ),
                        )
                    )
                fig.update_layout(title=f"Scatter 2D (Sampel {len(samp):,})", xaxis_title="Tenure (Bln)", yaxis_title="MonthlyCharges ($)")
                show(fig, 375, legend_top=True)

            st.markdown("**Tabel Probabilitas Bertahan per Milestone Waktu**")
            st.dataframe(
                pd.DataFrame(surv_rows).style.format({f"Bulan {b}": "{:.1%}" for b in BULAN}, na_rep="- (di luar data)"),
                width="stretch",
                hide_index=True,
            )

        section_header("Target Retensi Aktif & Unduh CSV")
        top = show_order[0]
        aktif = FDF[(FDF["Cluster"] == top) & (FDF["Churn"] == "No")]
        kolom = [
            "customerID", "tenure", "MonthlyCharges", "Total_AddOns", "Contract",
            "InternetService", "TechSupport", "PaymentMethod", "AutoPay_Flag",
        ]
        aktif = aktif[kolom].sort_values("MonthlyCharges", ascending=False)
        st.caption(f"Terdapat {len(aktif):,} pelanggan aktif di segmen {LABEL[top]} (diurutkan dari tagihan tertinggi).")
        st.download_button(
            f"Unduh Daftar Target Retensi K{top} (CSV)",
            aktif.to_csv(index=False).encode("utf-8"),
            file_name=f"pelanggan_aktif_berisiko_K{top}.csv",
            mime="text/csv",
        )
        with st.expander("Pratinjau Tabel Daftar Pelanggan Aktif Berisiko"):
            st.dataframe(aktif, width="stretch", hide_index=True, height=300)

        render_step_footer(
            1,
            3,
            f"Prioritas utama terpusat pada {LABEL[top]}. Lanjut ke Simulator Jarak Huang untuk menguji profil pelanggan baru.",
        )

    # ------------------------------------------------------------------ TAHAP 04
    else:
        stage_bullets(
            "TAHAP 04 : KALKULATOR JARAK HUANG REAL-TIME",
            [
                "<b>Rumus:</b> <code>d(x, q) = Sum((z - q)^2) + gamma x Sum(delta)</code> memakai parameter z-score pelatihan.",
                "<b>Pemecahan Visual:</b> Batang <b>Abu-abu</b> = jarak numerik, batang <b>Kuning</b> = penalti ketidakcocokan kategorik.",
                "<b>Eksperimen Gamma:</b> Geser slider gamma untuk melihat pengaruh bobot kategorik tanpa mengubah prototipe.",
            ],
        )

        left, right = st.columns([1, 1.55], gap="large")
        opsi = {c: sorted(DF[c].unique()) for c in CAT_COLS}
        with left:
            section_header("Input Profil Pelanggan")
            internet = st.selectbox(
                "InternetService", opsi["InternetService"], index=opsi["InternetService"].index("Fiber optic")
            )
            tenure = st.slider("tenure (bulan)", 0, 72, 5)
            monthly = st.slider("MonthlyCharges ($)", 18.0, 120.0, 85.0, step=0.05)
            if internet == "No":
                st.slider("Total_AddOns", 0, 6, 0, disabled=True, key="addons_locked")
                addons = 0
                st.caption("TERKUNCI: 0 add-on karena tanpa layanan internet.")
                if monthly > 30.0:
                    st.warning("Catatan: pelanggan tanpa internet umumnya bertagihan $18 sampai $27/bln.")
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
            gamma = st.slider("Bobot Gamma Simulasi", 0.0, 3.0, float(ART["final_gamma"]), step=0.05)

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
            section_header("Hasil Klasifikasi & Pemecahan Jarak")
            render_animated_kpis(
                [
                    {
                        "label": "Jarak Terkecil",
                        "target": round(float(d_tot[win]), 4),
                        "decimals": 4,
                        "prefix": "",
                        "suffix": "",
                        "sub": f"Num {d_num[win]:.3f} + Kat {d_cat[win]:.3f}",
                        "accent": COLOR[win],
                        "badge": f"KLASTER K{win}",
                    },
                    {
                        "label": "Churn Segmen",
                        "target": round(float(hist_churn), 1),
                        "decimals": 1,
                        "prefix": "",
                        "suffix": "%",
                        "sub": f"Baseline {BASELINE:.1f}%",
                        "accent": GOLD if hist_churn >= BASELINE else "#0284C7",
                        "badge": info["risiko"].upper(),
                    },
                    {
                        "label": "Beda Kategorik",
                        "target": int(mism_count[win]),
                        "decimals": 0,
                        "prefix": "",
                        "suffix": f" / {len(CAT_COLS)}",
                        "sub": f"Bobot gamma = {gamma:.2f}",
                        "accent": GRAY_NEUTRAL,
                        "badge": "SUM(DELTA)",
                    },
                ],
                height=150,
            )

            pill_text_win = "#0F172A" if COLOR[win] == GOLD else "#FFFFFF"
            render_html(
                f"""
                <div class="persona-card" style="border-left: 6px solid {COLOR[win]}; margin-bottom: 14px;">
                    <div class="persona-top">
                        <h4>Segmen Terdekat: K{win} | {html.escape(info['persona'])}</h4>
                        <span class="pill-tag" style="background:{COLOR[win]};color:{pill_text_win};">Prioritas {info['prioritas']}</span>
                    </div>
                    <ul class="persona-bullets">
                        <li><b>Aksi Retensi:</b> {html.escape(shorten_strategy(info['strategi']))}</li>
                    </ul>
                </div>
                """
            )

            if win != win_final:
                arah = "besar" if gamma > ART["final_gamma"] else "kecil"
                dominan = "kategorik" if gamma > ART["final_gamma"] else "numerik"
                st.warning(
                    f"Segmen bergeser dari K{win_final} (gamma = {ART['final_gamma']}) ke K{win} karena gamma lebih {arah} "
                    f"(komponen {dominan} lebih dominan)."
                )

            dist = pd.DataFrame(
                {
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
                    name="Numerik: Sum((z - q)^2)",
                    marker=dict(color=GRAY_NEUTRAL, line=dict(color="#0F172A", width=0.6)),
                    customdata=np.stack([dist["Total"], dist["Kategorik"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Numerik: <b>%{x:.4f}</b><br>"
                        "Kategorik: %{customdata[1]:.4f}<br>"
                        "Total Jarak: <b>%{customdata[0]:.4f}</b>"
                        "<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Bar(
                    y=dist["Segmen"],
                    x=dist["Kategorik"],
                    orientation="h",
                    name=f"Kategorik: gamma x Sum(delta) [{gamma:.2f}]",
                    marker=dict(color=GOLD, line=dict(color="#0F172A", width=0.6)),
                    text=dist["Total"].map(lambda v: f"Total {v:.3f}"),
                    textposition="outside",
                    textfont=dict(color=TEXT_DARK, size=11),
                    customdata=np.stack([dist["Total"], dist["Mismatch"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Kategorik: <b>%{x:.4f}</b><br>"
                        "Beda Atribut: %{customdata[1]} / 7<br>"
                        "Total Jarak: <b>%{customdata[0]:.4f}</b>"
                        "<extra></extra>"
                    ),
                )
            )
            fig.update_xaxes(range=[0, max(float(d_tot.max()) * 1.28, 1.0)])
            fig.update_layout(
                barmode="stack",
                title="Jarak Huang ke Setiap Prototipe (Makin Pendek Makin Dekat)",
                xaxis_title="Nilai Jarak Huang",
            )
            show(fig, 355, legend_top=True)

            with st.expander(f"Lihat Rincian Perhitungan Atribut terhadap Prototipe K{win}"):
                t_cat, t_num = st.columns(2, gap="medium")
                with t_cat:
                    tr = pd.DataFrame(
                        {
                            "Atribut": CAT_COLS,
                            "Input": x_cat,
                            f"K{win}": CENT_CAT[win],
                            "delta": mism[win],
                            "Status": np.where(mism[win] == 0, "COCOK", "BEDA"),
                        }
                    )
                    st.markdown("**Atribut Kategorik**")
                    st.dataframe(tr, width="stretch", hide_index=True)
                with t_num:
                    nz = pd.DataFrame(
                        {
                            "Fitur": NUM_COLS,
                            "Input": x_num,
                            "z": x_z,
                            f"q_K{win}": CENT_Z[win] * NUM_STDS.values + NUM_MEANS.values,
                            "(z-q)^2": (x_z - CENT_Z[win]) ** 2,
                        }
                    )
                    st.markdown("**Atribut Numerik**")
                    st.dataframe(
                        nz.style.format({c: "{:.3f}" for c in nz.columns if c != "Fitur"}),
                        width="stretch",
                        hide_index=True,
                    )

        render_step_footer(
            2,
            None,
            "Simulasi selesai. Anda dapat kembali ke tahap sebelumnya atau ubah profil pelanggan di kiri untuk menguji skenario lain.",
        )


# ==============================================================================
# FOOTER CREDIT
# ==============================================================================
render_html(
    """
    <div class="footer-bar">
        <div><strong>Telco Customer Churn Intelligence</strong> | Tugas Mata Kuliah Data Mining, Departemen Statistika FSAD ITS</div>
        <div>Disusun oleh <strong>Baiq Bening Rahmadiani (5003241094)</strong></div>
    </div>
    """
)
