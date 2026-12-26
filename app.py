"""
Telco Customer Churn Intelligence | K-Prototypes Mixed-Data Segmentation
Data Mining and Visualization
Baiq Bening Rahmadiani (5003241094)

Jalankan notebook `telco_kprototypes_analysis.ipynb` sampai sel terakhir
agar keempat artefak terbentuk, lalu jalankan: streamlit run app.py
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
    """Buat favicon aplikasi bertema Hitam-Kuning secara prosedural."""
    try:
        from PIL import Image, ImageDraw

        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            [2, 2, 61, 61], radius=16, fill=(14, 17, 26, 255), outline=(250, 204, 21, 255), width=3
        )
        draw.rounded_rectangle([14, 38, 22, 50], radius=3, fill=(239, 68, 68, 255))
        draw.rounded_rectangle([27, 27, 36, 50], radius=3, fill=(249, 115, 22, 255))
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
    """Render HTML/CSS bersih tanpa risiko bug indentasi Markdown."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


# ==============================================================================
# CUSTOM SVG LOGO & ILUSTRASI PERSONA (SINGLE-LINE CLEAN VECTOR)
# ==============================================================================
LOGO_SVG_HERO = (
    '<svg width="48" height="48" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="gWarm" x1="8" y1="54" x2="56" y2="10" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#EF4444"/><stop offset="50%" stop-color="#F97316"/><stop offset="100%" stop-color="#FACC15"/>'
    '</linearGradient>'
    '</defs>'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="#121622" stroke="url(#gWarm)" stroke-width="2.2"/>'
    '<rect x="13" y="38" width="8" height="13" rx="3" fill="#EF4444"/>'
    '<rect x="28" y="28" width="8" height="23" rx="3" fill="#F97316"/>'
    '<rect x="43" y="17" width="8" height="34" rx="3" fill="#FACC15"/>'
    '<circle cx="17" cy="21" r="4.5" fill="#FACC15"/>'
    '<circle cx="17" cy="21" r="8.5" stroke="#FACC15" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.65"/>'
    '</svg>'
)

LOGO_SVG_SIDEBAR = (
    '<svg width="34" height="34" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="#141826" stroke="#FACC15" stroke-width="2.4"/>'
    '<rect x="14" y="38" width="8" height="13" rx="3" fill="#EF4444"/>'
    '<rect x="28" y="28" width="8" height="23" rx="3" fill="#F97316"/>'
    '<rect x="42" y="17" width="8" height="34" rx="3" fill="#FACC15"/>'
    '<circle cx="18" cy="20" r="4.5" fill="#FACC15"/>'
    '</svg>'
)


def get_persona_illustration(persona_name: str, internet_mode: str, accent: str, size: int = 58) -> str:
    """
    Buat ilustrasi SVG unik yang langsung membedakan karakter tiap segmen:
    - Pendatang Baru Premium Fiber (K0): Orang baru + sinyal fiber cepat + sparkle
    - Pendatang Baru Hemat Non-Internet (K1): Orang baru + koin hemat + tanda no internet
    - Loyalis Premium (K3): Orang ber-mahkota VIP + bintang premium
    - Loyalis Hemat Non-Internet (K2): Orang hemat + perisai loyal + tanda no internet
    """
    pname = persona_name.lower()
    is_new = "pendatang" in pname
    is_premium = "premium" in pname
    is_no_net = (internet_mode == "No") or ("tanpa internet" in pname)

    bg_tint = f"{accent}1F"
    border_tint = f"{accent}66"

    if is_new and is_premium:
        # K0: Pendatang Baru Premium Fiber (orang baru + sinyal wifi fiber + badge NEW sparkle)
        inner = (
            f'<circle cx="28" cy="25" r="7.5" fill="{accent}" opacity="0.95"/>'
            f'<path d="M15 49C15 41.5 20.5 36.5 28 36.5C35.5 36.5 41 41.5 41 49" fill="{accent}" opacity="0.28" stroke="{accent}" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M41 21C44.5 18 49.5 18 53 21" stroke="#FEF08A" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M43.5 25.5C45.5 23.8 48.5 23.8 50.5 25.5" stroke="#FEF08A" stroke-width="2.2" stroke-linecap="round"/>'
            '<circle cx="47" cy="29.5" r="1.8" fill="#FEF08A"/>'
            '<path d="M15 14L16.4 17.6L20 19L16.4 20.4L15 24L13.6 20.4L10 19L13.6 17.6L15 14Z" fill="#FEF08A"/>'
        )
    elif is_new and is_no_net:
        # K1: Pendatang Baru Hemat + No Internet (orang baru + koin hemat + ikon wi-fi dicoret)
        inner = (
            f'<circle cx="24" cy="25" r="7" fill="{accent}" opacity="0.95"/>'
            f'<path d="M12 49C12 42 17 37 24 37C31 37 36 42 36 49" fill="{accent}" opacity="0.25" stroke="{accent}" stroke-width="2.2" stroke-linecap="round"/>'
            '<circle cx="46" cy="43" r="8" fill="#141824" stroke="#FACC15" stroke-width="1.8"/>'
            '<text x="46" y="46.5" text-anchor="middle" fill="#FACC15" font-size="10" font-weight="800" font-family="sans-serif">$</text>'
            '<circle cx="47" cy="19" r="9.5" fill="#141824" stroke="#F87171" stroke-width="1.8"/>'
            '<path d="M42.5 18.5C45 16.5 49 16.5 51.5 18.5" stroke="#94A3B8" stroke-width="1.6" stroke-linecap="round"/>'
            '<circle cx="47" cy="22.5" r="1.4" fill="#94A3B8"/>'
            '<line x1="40.5" y1="25.5" x2="53.5" y2="12.5" stroke="#F87171" stroke-width="2.2" stroke-linecap="round"/>'
        )
    elif (not is_new) and is_premium:
        # K3: Loyalis Premium (orang vibes premium dengan mahkota + kilau berlian)
        inner = (
            '<path d="M22 18L24.5 11.5L30 15.5L35.5 11.5L38 18H22Z" fill="#FACC15" stroke="#FEF08A" stroke-width="1.2" stroke-linejoin="round"/>'
            f'<circle cx="30" cy="27.5" r="7.5" fill="{accent}" opacity="0.95"/>'
            f'<path d="M16 50C16 42.2 22 37.5 30 37.5C38 37.5 44 42.2 44 50" fill="{accent}" opacity="0.28" stroke="{accent}" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M50 18L51.5 21.5L55 23L51.5 24.5L50 28L48.5 24.5L45 23L48.5 21.5L50 18Z" fill="#FDE047"/>'
            '<path d="M13 24L14 26.5L16.5 27.5L14 28.5L13 31L12 28.5L9.5 27.5L12 26.5L13 24Z" fill="#FDE047" opacity="0.8"/>'
        )
    else:
        # K2 (Loyalis Hemat + No Internet): orang hemat + perisai loyal + tanda no internet
        inner = (
            f'<circle cx="24" cy="25" r="7" fill="{accent}" opacity="0.95"/>'
            f'<path d="M12 49C12 42 17 37 24 37C31 37 36 42 36 49" fill="{accent}" opacity="0.25" stroke="{accent}" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M46 34L53 37V43C53 47.5 49.8 50.8 46 52C42.2 50.8 39 47.5 39 43V37L46 34Z" fill="#141824" stroke="#FACC15" stroke-width="1.8" stroke-linejoin="round"/>'
            '<path d="M43 43L45.2 45.2L49.5 40.8" stroke="#FACC15" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            '<circle cx="47" cy="18" r="9" fill="#141824" stroke="#94A3B8" stroke-width="1.6"/>'
            '<path d="M42.8 17.5C45.2 15.6 48.8 15.6 51.2 17.5" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round"/>'
            '<circle cx="47" cy="21.2" r="1.3" fill="#94A3B8"/>'
            '<line x1="41" y1="24" x2="53" y2="12" stroke="#FACC15" stroke-width="2" stroke-linecap="round"/>'
        )

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
        f'<rect x="1.5" y="1.5" width="61" height="61" rx="16" fill="{bg_tint}" stroke="{border_tint}" stroke-width="1.6"/>'
        f'{inner}'
        '</svg>'
    )


# ==============================================================================
# KONSTANTA & SATU SHADE SPEKTRUM RISIKO (MERAH -> ORANYE -> AMBER -> KUNING)
# ==============================================================================
BASE = Path(__file__).parent
FILES = {
    "artefak": BASE / "telco_kproto_artefak.joblib",
    "data": BASE / "telco_clustered_data.csv",
    "k_eval": BASE / "telco_k_eval.csv",
    "gamma_eval": BASE / "telco_gamma_eval.csv",
}

TEXT_MAIN = "#F8FAFC"
TEXT_SOFT = "#CBD5E1"
GOLD = "#FACC15"
AMBER = "#F59E0B"
ORANGE = "#F97316"
CRIMSON = "#EF4444"
SLATE_GLASS = "rgba(148, 163, 184, 0.45)"

# Warna biner konsisten: Yes = Kuning, No = Glass Slate lembut (minim abu pekat)
BINARY_COLORS = {"Yes": GOLD, "No": "#475569"}

# Satu shade spektrum risiko: makin tinggi prioritas makin merah, makin turun makin kuning
RISK_SPECTRUM = [
    "#EF4444",  # Prioritas 1: Merah Crimson (Risiko Tertinggi)
    "#F97316",  # Prioritas 2: Oranye Terang (Risiko Sedang)
    "#F59E0B",  # Prioritas 3: Amber Hangat (Risiko Rendah)
    "#FACC15",  # Prioritas 4: Kuning Emas (Sangat Stabil)
    "#FDE047",
    "#FEF08A",
]

# Simbol marker berbeda per segmen agar pemisahan segmen makin jelas pada Scatter/Snake plot
SEGMENT_MARKERS = ["circle", "diamond", "square", "triangle-up", "star", "cross"]

# Skala heatmap konsisten mengikuti spektrum Kuning -> Oranye -> Merah di atas latar gelap
HEATMAP_WARM_DARK = [
    [0.00, "#171B26"],
    [0.25, "#423310"],
    [0.55, "#D97706"],
    [0.80, "#EA580C"],
    [1.00, "#EF4444"],
]

BULAN = [6, 12, 24, 36, 48, 60]
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ==============================================================================
# GLOBAL CSS: DARK GLASSMORPHISM CLEAN + PLUS JAKARTA SANS & SPACE GROTESK
# ==============================================================================
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

    html, body, .stApp, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Suasana luar gelap modern dengan bias hangat sangat halus (tanpa blok abu-abu berat) */
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #0A0C12 !important;
        background-image:
            radial-gradient(circle at 14% 0%, rgba(250, 204, 21, 0.11), transparent 34%),
            radial-gradient(circle at 86% 6%, rgba(239, 68, 68, 0.08), transparent 30%),
            radial-gradient(circle at 50% 100%, rgba(245, 158, 11, 0.06), transparent 40%) !important;
    }

    [data-testid="stHeader"] {
        background: rgba(10, 12, 18, 0.72) !important;
        backdrop-filter: blur(12px);
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3.2rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        max-width: 1360px !important;
    }

    /* ---------------- SIDEBAR GLASS GELAP ---------------- */
    [data-testid="stSidebar"] {
        background: rgba(12, 15, 23, 0.88) !important;
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background: rgba(250, 204, 21, 0.18) !important;
        border: 1px solid rgba(250, 204, 21, 0.45) !important;
        border-radius: 7px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] span {
        color: #FEF08A !important;
        font-weight: 600 !important;
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ---------------- HERO HEADER (CLEAN DARK GLASS, TANPA SHINY BERLEBIHAN) ---------------- */
    .hero-card {
        background: linear-gradient(135deg, rgba(22, 26, 38, 0.88) 0%, rgba(14, 17, 26, 0.92) 65%, rgba(36, 28, 12, 0.80) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(250, 204, 21, 0.24);
        border-radius: 20px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        animation: fadeSlideUp 0.4s ease-out;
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
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: #FACC15;
        margin-bottom: 4px;
    }
    .hero-title {
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.88rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-title span {
        color: #FACC15;
    }
    .hero-credit {
        text-align: right;
        padding: 9px 16px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-credit-name {
        font-size: 0.87rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .hero-credit-nrp {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.78rem;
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
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        font-size: 0.77rem;
    }
    .flow-chip {
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
        color: #94A3B8;
        font-weight: 600;
    }
    .flow-chip.active {
        background: rgba(250, 204, 21, 0.16);
        border-color: rgba(250, 204, 21, 0.55);
        color: #FEF08A;
    }
    .flow-chip b {
        color: #FACC15;
        font-family: 'Space Grotesk', sans-serif;
    }
    .flow-arrow {
        color: rgba(250, 204, 21, 0.65);
        font-weight: 700;
    }

    /* ---------------- TOMBOL NAVIGASI PIL MEMBULAT (GLASSY) ---------------- */
    div[data-testid="stButton"] button {
        border-radius: 999px !important;
        padding: 0.60rem 1.05rem !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    div[data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #FACC15 0%, #EAB308 100%) !important;
        color: #0A0C12 !important;
        border: 1px solid #FEF08A !important;
        box-shadow: 0 6px 18px rgba(250, 204, 21, 0.24) !important;
    }
    div[data-testid="stButton"] button[kind="primary"] p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
    div[data-testid="stButton"] button[data-testid="baseButton-primary"] p {
        color: #0A0C12 !important;
        font-weight: 800 !important;
    }
    div[data-testid="stButton"] button[kind="secondary"],
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"] {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
    }
    div[data-testid="stButton"] button[kind="secondary"] p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] p,
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"] p {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover,
    div[data-testid="stButton"] button[data-testid="baseButton-secondary"]:hover {
        background: rgba(250, 204, 21, 0.12) !important;
        border-color: rgba(250, 204, 21, 0.45) !important;
        transform: translateY(-1px);
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover p,
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover p {
        color: #FDE047 !important;
    }

    /* ---------------- MAIN WORKSPACE: GLASS EFFECT (SEPERTI HEADER) ---------------- */
    .st-key-main_workspace,
    div[class*="st-key-main_workspace"],
    .st-key-empty_workspace,
    div[class*="st-key-empty_workspace"] {
        background: linear-gradient(180deg, rgba(22, 26, 38, 0.72) 0%, rgba(14, 17, 26, 0.80) 100%) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-radius: 22px !important;
        padding: 26px 30px 30px 30px !important;
        margin-top: 14px !important;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }
    /* Pastikan semua teks native di dalam workspace selalu terang & tajam */
    .st-key-main_workspace p,
    .st-key-main_workspace li,
    .st-key-main_workspace label,
    .st-key-main_workspace h1,
    .st-key-main_workspace h2,
    .st-key-main_workspace h3,
    .st-key-main_workspace h4,
    .st-key-main_workspace [data-testid="stWidgetLabel"] p,
    .st-key-main_workspace [data-testid="stRadio"] p {
        color: #F1F5F9 !important;
    }
    .st-key-main_workspace .stCaption,
    .st-key-main_workspace .stCaption p {
        color: #94A3B8 !important;
    }
    .st-key-main_workspace div[data-testid="stButton"] button[kind="primary"] p,
    .st-key-main_workspace div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
        color: #0A0C12 !important;
    }
    .st-key-main_workspace .stDownloadButton button {
        background: linear-gradient(135deg, #FACC15 0%, #EAB308 100%) !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.55rem 1.35rem !important;
        box-shadow: 0 6px 16px rgba(250, 204, 21, 0.22) !important;
    }
    .st-key-main_workspace .stDownloadButton button p,
    .st-key-main_workspace .stDownloadButton button span {
        color: #0A0C12 !important;
        font-weight: 800 !important;
    }

    /* Grafik Plotly di dalam kartu glass yang clean (tanpa garis hitam) */
    .st-key-main_workspace [data-testid="stPlotlyChart"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 8px 8px 4px 8px !important;
    }

    /* Glass panel input di Tab 4 */
    .st-key-sim_form {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
        margin-bottom: 16px !important;
    }

    /* ---------------- KOMPONEN RINGKAS GLASS ---------------- */
    .stage-box {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-left: 3px solid #FACC15;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 20px;
    }
    .stage-kicker {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        color: #FACC15;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .bullet-list {
        margin: 0;
        padding-left: 18px;
        font-size: 0.87rem;
        line-height: 1.62;
        color: #CBD5E1;
    }
    .bullet-list li {
        margin-bottom: 3px;
        color: #CBD5E1 !important;
    }
    .bullet-list b {
        color: #FFFFFF !important;
    }

    .insight-strip {
        background: rgba(250, 204, 21, 0.07);
        border: 1px solid rgba(250, 204, 21, 0.22);
        border-radius: 12px;
        padding: 12px 16px;
        margin: 10px 0 18px 0;
    }
    .insight-strip ul {
        margin: 0;
        padding-left: 18px;
        font-size: 0.84rem;
        line-height: 1.58;
        color: #E2E8F0;
    }

    .sec-head {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 26px 0 12px 0;
    }
    .sec-bar {
        width: 4px;
        height: 20px;
        border-radius: 4px;
        background: linear-gradient(180deg, #FACC15 0%, #EF4444 100%);
    }
    .sec-title {
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.10rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }

    /* ---------------- KARTU PERSONA KLASTER (DISTINCT SEGMENT GLASS CARDS) ---------------- */
    .persona-card {
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-radius: 18px;
        padding: 20px 22px;
        margin-bottom: 16px;
        color: #F1F5F9;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        animation: fadeSlideUp 0.45s ease-out;
    }
    .persona-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 34px rgba(0, 0, 0, 0.40);
    }
    .persona-header {
        display: flex;
        align-items: center;
        gap: 15px;
        margin-bottom: 14px;
    }
    .persona-title-wrap {
        flex: 1;
        min-width: 0;
    }
    .persona-arch {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 3px;
    }
    .persona-card h4 {
        margin: 0;
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .pill-tag {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .risk-meter-wrap {
        margin-bottom: 14px;
    }
    .risk-meter-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #CBD5E1;
        margin-bottom: 5px;
    }
    .risk-meter-track {
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        overflow: hidden;
    }
    .risk-meter-fill {
        height: 100%;
        border-radius: 999px;
    }
    .persona-stats {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-bottom: 13px;
        padding: 10px 12px;
        border-radius: 12px;
        background: rgba(10, 12, 18, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.07);
    }
    .pstat-label {
        font-size: 0.66rem;
        color: #94A3B8;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pstat-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .persona-bullets {
        margin: 0;
        padding-left: 17px;
        font-size: 0.83rem;
        line-height: 1.55;
        color: #CBD5E1;
    }
    .persona-bullets li {
        margin-bottom: 4px;
    }
    .persona-bullets b {
        color: #F8FAFC;
    }

    /* ---------------- TAB 4 VERDICT BANNER ---------------- */
    .verdict-card {
        display: flex;
        align-items: center;
        gap: 18px;
        flex-wrap: wrap;
        backdrop-filter: blur(14px);
        border-radius: 18px;
        padding: 20px 22px;
        margin-bottom: 16px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.30);
    }
    .verdict-main {
        flex: 1;
        min-width: 240px;
    }
    .verdict-kicker {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .verdict-title {
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.38rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 6px 0;
    }
    .verdict-action {
        font-size: 0.86rem;
        color: #E2E8F0;
        line-height: 1.5;
        margin: 0;
    }

    /* Sidebar dark chips */
    .side-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding-bottom: 12px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    }
    .side-model-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        margin-top: 8px;
    }
    .side-chip {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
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
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.98rem;
        font-weight: 700;
        color: #FACC15;
    }
    .legend-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 11px;
        padding: 10px 12px;
        margin-top: 8px;
        font-size: 0.77rem;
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

    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-radius: 14px !important;
        margin-top: 14px;
    }

    .footer-bar {
        margin-top: 22px;
        padding: 14px 4px 0 4px;
        border-top: 1px solid rgba(255, 255, 255, 0.10);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 0.80rem;
        color: #94A3B8;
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
COLOR = {c: RISK_SPECTRUM[i % len(RISK_SPECTRUM)] for i, c in enumerate(ORDER)}
MARKER = {c: SEGMENT_MARKERS[i % len(SEGMENT_MARKERS)] for i, c in enumerate(ORDER)}
LABEL = {c: f"K{c} | {PERSONA[c]['persona']}" for c in ORDER}
BASELINE = DF["Churn_Flag"].mean() * 100
DF["Segmen"] = DF["Cluster"].map(LABEL)


# ==============================================================================
# STATE NAVIGASI & PRESET SIMULATOR TAB 4
# ==============================================================================
STAGES = [
    ("01 | Diagnosis & EDA", "01", "Audit & EDA"),
    ("02 | Kalibrasi Model", "02", "Kalibrasi K-Prototypes"),
    ("03 | Segmen & Survival", "03", "Segmen & Survival"),
    ("04 | Simulator Jarak", "04", "Simulator Jarak Huang"),
]
if "active_stage" not in st.session_state:
    st.session_state["active_stage"] = 0

SIM_DEFAULTS = {
    "sim_internet": "Fiber optic",
    "sim_tenure": 5,
    "sim_monthly": 85.0,
    "sim_addons": 1,
    "sim_senior": "No",
    "sim_partner": "No",
    "sim_dependents": "No",
    "sim_paperless": "Yes",
    "sim_contract": "Month-to-month",
    "sim_payment": "Electronic check",
    "sim_gamma": float(ART["final_gamma"]),
}
for k_sim, v_sim in SIM_DEFAULTS.items():
    if k_sim not in st.session_state:
        st.session_state[k_sim] = v_sim


def set_stage(idx: int):
    st.session_state["active_stage"] = idx


def apply_sim_preset(preset_dict: dict):
    for k_sim, v_sim in preset_dict.items():
        st.session_state[k_sim] = v_sim


# ==============================================================================
# HELPER UI RINGKAS, ANIMATED GLASS KPI & CLEAN PLOTLY
# ==============================================================================
def workspace_container(key_name: str = "main_workspace"):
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


def segment_archetype_label(persona_name: str) -> str:
    p = persona_name.lower()
    stage = "PENDATANG BARU" if "pendatang" in p else ("LOYALIS" if "loyalis" in p else "BERKEMBANG")
    tier = "PREMIUM" if "premium" in p else "HEMAT"
    net = "NON-INTERNET" if "tanpa internet" in p and "dsl" not in p else ("FIBER" if "fiber" in p else "DSL / NON-NET")
    return f"{stage} • {tier} • {net}"


def render_animated_kpis(cards_data: list, height: int = 152):
    """Render Dark Glass KPI Cards yang clean dengan animasi angka count-up halus (tanpa kilau berlebihan)."""
    payload = json.dumps(cards_data)
    cols = len(cards_data)
    html_block = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: transparent;
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #F8FAFC;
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
        background: linear-gradient(155deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.02) 100%);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: transform 0.22s ease, border-color 0.22s ease;
        opacity: 0;
        transform: translateY(8px);
        animation: cardIn 0.45s ease forwards;
      }}
      .kpi-card:hover {{
        transform: translateY(-3px);
        border-color: var(--accent, #FACC15);
      }}
      .kpi-card::before {{
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: var(--accent, #FACC15);
      }}
      @keyframes cardIn {{
        to {{ opacity: 1; transform: translateY(0); }}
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
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
      }}
      .kpi-pill {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.65rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(250, 204, 21, 0.14);
        border: 1px solid rgba(250, 204, 21, 0.32);
        color: #FDE047;
        white-space: nowrap;
      }}
      .kpi-val {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.92rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.12;
        color: #FFFFFF;
        margin-bottom: 7px;
      }}
      .kpi-sub {{
        font-size: 0.78rem;
        color: #CBD5E1;
        font-weight: 500;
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
          el.style.setProperty("--accent", c.accent || "#FACC15");
          el.style.animationDelay = (idx * 80) + "ms";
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
            const duration = 850 + idx * 120;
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


def show(fig, height: int = 370, legend_top: bool = True):
    """Render grafik Plotly ultra-clean transparan di atas glass gelap, tanpa garis outline hitam."""
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=TEXT_MAIN),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=14.5, color=TEXT_MAIN), x=0.01, xanchor="left"),
        margin=dict(l=18, r=18, t=54, b=24),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="#121622",
            bordercolor=GOLD,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#F8FAFC"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.07)",
        zeroline=False,
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#94A3B8"),
    )
    if legend_top:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(0, 0, 0, 0)",
                font=dict(size=11, color="#E2E8F0"),
            )
        )
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


def render_step_footer(prev_idx, next_idx, summary_text: str):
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
# SIDEBAR: BRAND LOGO, FILTER, PARAMETER MODEL & SPEKTRUM RISIKO
# ==============================================================================
with st.sidebar:
    render_html(
        f"""
        <div class="side-brand">
            {LOGO_SVG_SIDEBAR}
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:0.68rem;color:#FACC15;letter-spacing:0.10em;font-weight:700;">TELCO INTEL</div>
                <div style="font-size:1.00rem;font-weight:800;color:#FFFFFF;line-height:1.2;">K-Prototypes Lab</div>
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
            <div class="side-chip-v" style="font-size:1.15rem;">{len(FDF):,} <span style="font-size:0.75rem;color:#CBD5E1;">/ {len(DF):,} ({len(FDF)/len(DF)*100:.1f}%)</span></div>
        </div>
        """
    )
    st.caption("Berlaku untuk Tahap 01 dan Tahap 03.")

    st.divider()
    render_html(
        f"""
        <div style="font-family:'Space Grotesk',sans-serif;font-size:0.70rem;color:#FACC15;letter-spacing:0.08em;font-weight:700;">MODEL AKTIF</div>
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
        <div style="font-family:'Space Grotesk',sans-serif;font-size:0.70rem;color:#FACC15;letter-spacing:0.08em;font-weight:700;">SPEKTRUM PRIORITAS</div>
        <div class="legend-card">
            <div class="legend-row"><span class="swatch" style="background:#EF4444;"></span><span><b>Prioritas 1</b> (Risiko Tertinggi)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#F97316;"></span><span><b>Prioritas 2</b> (Risiko Sedang)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#F59E0B;"></span><span><b>Prioritas 3</b> (Risiko Rendah)</span></div>
            <div class="legend-row"><span class="swatch" style="background:#FACC15;"></span><span><b>Prioritas 4</b> (Sangat Stabil)</span></div>
        </div>
        """
    )

    st.divider()
    render_html(
        """
        <div style="font-size:0.76rem;color:#94A3B8;line-height:1.55;">
            <div style="color:#FACC15;font-weight:700;">Data Mining and Visualization</div>
            <div style="margin-top:5px;color:#F8FAFC;font-weight:700;">Baiq Bening Rahmadiani</div>
            <div style="font-family:'Space Grotesk',sans-serif;color:#FDE047;">5003241094</div>
        </div>
        """
    )

if FDF.empty:
    with workspace_container("empty_workspace"):
        st.warning("Tidak ada pelanggan sesuai kombinasi filter. Longgarkan filter pada panel samping.")
    st.stop()


# ==============================================================================
# HERO BANNER + NAVIGASI PIL MEMBULAT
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
                    <div class="hero-kicker">Data Mining and Visualization</div>
                    <h1 class="hero-title">Telco Customer <span>Churn Intelligence</span></h1>
                </div>
            </div>
            <div class="hero-credit">
                <div class="hero-credit-name">Baiq Bening Rahmadiani</div>
                <div class="hero-credit-nrp">5003241094</div>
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
# WORKSPACE DARK GLASS (TRANSPARAN, MODERN, TEKS CERAH 100% TERBACA)
# ==============================================================================
with workspace_container("main_workspace"):

    # ------------------------------------------------------------------ TAHAP 01
    if active_idx == 0:
        stage_bullets(
            "TAHAP 01 : DIAGNOSIS CHURN & POLA DATA CAMPURAN",
            [
                "<b>Fokus:</b> Mengukur dampak pendapatan bulanan (MRR) dan memetakan pemicu churn sebelum klastering.",
                "<b>Unsupervised:</b> Label <b>Churn</b> tidak masuk ke K-Prototypes; hanya dipakai untuk validasi eksternal.",
                "<b>Warna Biner:</b> <b>Kuning</b> selalu menandai <b>Yes</b>, sedangkan <b>No</b> memakai slate transparan.",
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
                    "accent": GOLD,
                    "badge": "POPULASI",
                },
                {
                    "label": "Tingkat Churn",
                    "target": round(float(churn_rate), 2),
                    "decimals": 2,
                    "prefix": "",
                    "suffix": "%",
                    "sub": f"{delta_bl:+.2f} pp vs baseline {BASELINE:.2f}%",
                    "accent": CRIMSON,
                    "badge": "CHURN = YES",
                },
                {
                    "label": "Revenue at Risk / Bln",
                    "target": round(float(risk), 2),
                    "decimals": 2,
                    "prefix": "$",
                    "suffix": "",
                    "sub": f"{risk_pct:.2f}% dari total MRR {fmt_usd(mrr)}",
                    "accent": ORANGE,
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
                    "accent": AMBER,
                    "badge": "PER BULAN",
                },
            ],
            height=152,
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
            if mode.startswith("Khusus"):
                # Gradien hangat dari merah (0 add-on rawan) ke kuning (6 add-on aman)
                bar_colors = ["#EF4444", "#F25C38", "#F97316", "#F59E0B", "#EAB308", "#FACC15", "#FEF08A"][: len(sp)]
            else:
                bar_colors = [SLATE_GLASS] * len(sp)

            fig = go.Figure(
                go.Bar(
                    x=sp["Total_AddOns"],
                    y=sp["Churn"],
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    text=sp["Churn"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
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
                bargap=0.28,
            )
            fig.update_xaxes(dtick=1)
            show(fig, 355, legend_top=False)

            no_net = DF[DF["InternetService"] == "No"]
            insight_bullets(
                [
                    f"<b>Data gabungan bias:</b> 0 add-on tampak aman (21,4%) karena campur {len(no_net):,} pelanggan tanpa internet (churn {no_net['Churn_Flag'].mean() * 100:.1f}%).",
                    "<b>Khusus internet:</b> 0 add-on justru paling rawan (<b>52,2%</b>) lalu turun konsisten ke <b>5,3%</b> pada 6 add-on.",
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
                    colorscale=HEATMAP_WARM_DARK,
                    xgap=4,
                    ygap=4,
                    text=np.where(np.isnan(hm_rate.values), "-", np.char.add(np.round(hm_rate.values, 1).astype(str), "%")),
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=12, color="#FFFFFF"),
                    customdata=custom_hm,
                    hovertemplate=(
                        "<b>Kontrak: %{y}</b><br>"
                        "Metode Bayar: %{x}<br>"
                        "Churn Rate: <b>%{z:.2f}%</b><br>"
                        "Populasi: %{customdata[0]:,.0f} orang<br>"
                        "MRR at Risk: $%{customdata[1]:,.2f}/bln"
                        "<extra></extra>"
                    ),
                    colorbar=dict(title="Churn (%)", tickfont=dict(color="#CBD5E1"), outlinewidth=0),
                )
            )
            fig.update_layout(title="Hotspot 1: Contract vs PaymentMethod")
            show(fig, 365, legend_top=False)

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
                            marker=dict(color=BINARY_COLORS[status], line=dict(width=0)),
                            text=sub["Churn_Rate"].map(lambda v: f"{v:.1f}%"),
                            textposition="outside",
                            textfont=dict(color=TEXT_MAIN, size=11),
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
                    bargap=0.26,
                    bargroupgap=0.10,
                    title="Hotspot 2: InternetService vs TechSupport",
                    xaxis_title="InternetService",
                    yaxis_title="Churn Rate (%)",
                    yaxis_range=[0, max(float(it["Churn_Rate"].max()) * 1.22, 10)],
                )
                show(fig, 365, legend_top=True)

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
                                opacity=0.78 if status == "Yes" else 0.48,
                                marker=dict(color=BINARY_COLORS[status], line=dict(width=0)),
                                xbins=xbins,
                                nbinsx=None if var == "Total_AddOns" else 26,
                                hovertemplate=f"<b>{var}: %{{x}}{unit}</b><br>Churn = <b>{status}</b><br>Proporsi: <b>%{{y:.2f}}%</b><extra></extra>",
                            )
                        )
                    fig.update_layout(barmode="overlay", title=var, xaxis_title=var, yaxis_title="%")
                    if var == "Total_AddOns":
                        fig.update_xaxes(dtick=1)
                    show(fig, 280, legend_top=True)

            st.markdown(
                f"""
**Ringkasan Audit & Seleksi Fitur (10 Fitur Inti)**
- **Data Cleaning:** 7.043 baris, 0 duplikat `customerID`, 11 spasi kosong di `TotalCharges` (`tenure = 0`) diisi `0`.
- **3 Numerik (z-score `ddof=0`):** `{', '.join(NUM_COLS)}`
- **7 Kategorik:** `{', '.join(CAT_COLS)}`
- **Dikeluarkan:** `customerID`, `Churn` (validasi eksternal), `TotalCharges` ($r = 0,9996$), `gender` (50:50), `PhoneService` (90,3% Yes), `MultipleLines`, 6 add-on (diringkas ke `Total_AddOns`), `Charge_Shock_Ratio`.
"""
            )

        render_step_footer(
            None,
            1,
            "Hotspot churn terkumpul pada kontrak bulanan, Electronic check, dan Fiber optic tanpa TechSupport. Lanjut kalibrasi K-Prototypes.",
        )

    # ------------------------------------------------------------------ TAHAP 02
    elif active_idx == 1:
        fk = ART["final_k"]
        stage_bullets(
            "TAHAP 02 : KALIBRASI PARAMETER K-PROTOTYPES",
            [
                "<b>Pemilihan k:</b> Gabungan Elbow Curve (Cost), Gower Silhouette (n = 2.000), dan parsimoni bisnis.",
                "<b>Uji Gamma:</b> Menguji kestabilan segmen saat bobot kategorik diubah dari 0,25 ke 2,0.",
                "<b>Inisialisasi:</b> Membandingkan konvergensi metode <b>Cao</b> vs <b>Huang</b>.",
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
                    line=dict(color=GOLD, width=3),
                    marker=dict(size=9, color=GOLD),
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
                    arrowcolor=CRIMSON,
                    ax=46,
                    ay=-38,
                    bgcolor="#171B26",
                    bordercolor=CRIMSON,
                    font=dict(color="#FCA5A5", size=11),
                )
            fig.update_layout(title="Elbow Curve (Total Cost)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Cost")
            fig.update_xaxes(dtick=1)
            show(fig, 360, legend_top=False)

        with c2:
            fig = go.Figure(
                go.Scatter(
                    x=K_EVAL["k"],
                    y=K_EVAL["Gower_Silhouette"],
                    mode="lines+markers",
                    line=dict(color=ORANGE, width=3),
                    marker=dict(size=9, color=ORANGE),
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
                    arrowcolor=CRIMSON,
                    ax=46,
                    ay=38,
                    bgcolor="#171B26",
                    bordercolor=CRIMSON,
                    font=dict(color="#FCA5A5", size=11),
                )
            fig.update_layout(title="Gower Silhouette (n = 2.000)", xaxis_title="Jumlah Klaster (k)", yaxis_title="Silhouette")
            fig.update_xaxes(dtick=1)
            show(fig, 360, legend_top=False)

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
                marker=dict(color=ORANGE, opacity=0.85, line=dict(width=0)),
                text=gcao["Churn_Spread_%"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(color=TEXT_MAIN, size=11),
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
                line=dict(color=GOLD, width=3),
                marker=dict(size=9, color=GOLD),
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
        fig.update_layout(title="Stabilitas Rentang Churn vs Gower Silhouette", xaxis_title="Bobot Gamma", bargap=0.40)
        show(fig, 375, legend_top=True)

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
            f"Model final terkunci pada k = {fk}, gamma = {ART['final_gamma']}, init = {ART['final_init']}. Lanjut melihat 4 persona & survival.",
        )

    # ------------------------------------------------------------------ TAHAP 03
    elif active_idx == 2:
        stage_bullets(
            "TAHAP 03 : PROFIL 4 PERSONA, DAMPAK REVENUE & DAYA TAHAN",
            [
                "<b>Spektrum Warna Segmen:</b> Makin tinggi prioritas risiko makin <b>Merah</b>, makin stabil makin <b>Kuning</b>.",
                "<b>Identitas Unik:</b> Setiap segmen dibedakan lewat ilustrasi karakter, arketipe layanan, dan meter risiko churn.",
                "<b>Daya Tahan:</b> Kurva <b>Kaplan-Meier</b> memetakan bulan kritis tiap segmen plus ekspor target CSV.",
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

        section_header("Kartu Persona Klaster")
        for row_start in range(0, len(show_order), 2):
            row_items = show_order[row_start : row_start + 2]
            cols = st.columns(len(row_items), gap="large")
            for col, c in zip(cols, row_items):
                info, v = PERSONA[c], valid.loc[c]
                modes = FDF[FDF["Cluster"] == c][CAT_COLS].mode().iloc[0]
                delta = v["Churn"] - BASELINE
                accent = COLOR[c]
                pill_text = "#0A0C12" if accent in ["#F59E0B", "#FACC15", "#FDE047"] else "#FFFFFF"
                svg_avatar = get_persona_illustration(info["persona"], info.get("internet_mode", str(modes["InternetService"])), accent, size=58)
                arch_tag = segment_archetype_label(info["persona"])
                bar_width = min(max(float(v["Churn"]), 3.0), 100.0)
                with col:
                    render_html(
                        f"""
                        <div class="persona-card" style="background:linear-gradient(155deg, {accent}1C 0%, rgba(16,20,30,0.92) 55%); border:1px solid {accent}55;">
                            <div class="persona-header">
                                {svg_avatar}
                                <div class="persona-title-wrap">
                                    <div class="persona-arch" style="color:{accent};">{html.escape(arch_tag)}</div>
                                    <h4>K{c} | {html.escape(info['persona'])}</h4>
                                </div>
                                <span class="pill-tag" style="background:{accent};color:{pill_text};">Prioritas {info['prioritas']}</span>
                            </div>
                            <div class="risk-meter-wrap">
                                <div class="risk-meter-top">
                                    <span>Tingkat Risiko: <b style="color:{accent};">{html.escape(info['risiko'])}</b></span>
                                    <span><b>{v['Churn']:.1f}%</b> ({delta:+.1f} pp vs baseline)</span>
                                </div>
                                <div class="risk-meter-track">
                                    <div class="risk-meter-fill" style="width:{bar_width:.1f}%;background:{accent};"></div>
                                </div>
                            </div>
                            <div class="persona-stats">
                                <div>
                                    <div class="pstat-label">MRR at Risk</div>
                                    <div class="pstat-val" style="color:{accent};">{fmt_usd(v['Risk'])}</div>
                                </div>
                                <div>
                                    <div class="pstat-label">Populasi</div>
                                    <div class="pstat-val">{int(v['N']):,} <span style="font-size:0.74rem;color:#94A3B8;">({v['N']/len(FDF)*100:.0f}%)</span></div>
                                </div>
                                <div>
                                    <div class="pstat-label">Tenure / Tagihan</div>
                                    <div class="pstat-val">{v['Tenure']:.0f} bln | ${v['Monthly']:.0f}</div>
                                </div>
                            </div>
                            <ul class="persona-bullets">
                                <li><b>Karakter Dominan:</b> {html.escape(str(modes['Contract']))} | {html.escape(str(modes['InternetService']))} | {html.escape(str(modes['PaymentMethod']))} ({v['AddOns']:.1f} add-on).</li>
                                <li><b>Strategi:</b> {html.escape(shorten_strategy(info['strategi']))}</li>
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
                    marker=dict(color=[COLOR[c] for c in vplot["Cluster"]], line=dict(width=0)),
                    text=vplot["Churn"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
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
                line_dash="dot",
                line_color="rgba(248,250,252,0.55)",
                annotation_text=f"Baseline {BASELINE:.1f}%",
                annotation_font=dict(color="#E2E8F0"),
            )
            fig.update_layout(
                title="Churn Rate (%) per Segmen",
                xaxis_title="",
                yaxis_title="Churn Rate (%)",
                yaxis_range=[0, max(float(vplot["Churn"].max()) * 1.24, 10)],
                bargap=0.35,
            )
            show(fig, 370, legend_top=False)

        with c2:
            fig = go.Figure(
                go.Bar(
                    x=vplot["Segmen"],
                    y=vplot["Risk"],
                    marker=dict(color=[COLOR[c] for c in vplot["Cluster"]], line=dict(width=0)),
                    text=vplot["Risk"].map(lambda v: f"${v:,.0f}"),
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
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
                bargap=0.35,
            )
            show(fig, 370, legend_top=False)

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
        show(fig, 410, legend_top=True)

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
                        "accent": CRIMSON,
                        "badge": "SURVIVAL",
                    },
                    {
                        "label": "p-value Log-Rank",
                        "target": None,
                        "fallback_text": "< 1e-300" if lr.p_value == 0 else f"{lr.p_value:.2e}",
                        "sub": "Kurva antar segmen berbeda nyata (alpha = 0,05)",
                        "accent": ORANGE,
                        "badge": "SIGNIFIKAN",
                    },
                    {
                        "label": "Porsi Risk Prioritas 1",
                        "target": round(top_risk_share, 1),
                        "decimals": 1,
                        "prefix": "",
                        "suffix": "%",
                        "sub": f"Dari total MRR berisiko berasal dari K{top_cluster}",
                        "accent": GOLD,
                        "badge": f"KLASTER K{top_cluster}",
                    },
                ],
                height=148,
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
                            marker=dict(size=10, symbol=MARKER[c], color=COLOR[c]),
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
                fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.28)")
                fig.update_layout(title="Snake Plot (Z-Score Numerik)", xaxis_title="Fitur", yaxis_title="Z-Score (SD)")
                show(fig, 370, legend_top=True)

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
                            marker=dict(size=6, symbol=MARKER[c], opacity=0.72, color=COLOR[c], line=dict(width=0)),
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
                show(fig, 370, legend_top=True)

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
            f"Prioritas utama terpusat pada {LABEL[top]}. Lanjut ke Simulator Jarak untuk menebak segmen pelanggan baru.",
        )

    # ------------------------------------------------------------------ TAHAP 04 (REDESIGN CLEAN & JELAS)
    else:
        stage_bullets(
            "TAHAP 04 : SIMULATOR SEGMEN PELANGGAN BARU (JARAK HUANG)",
            [
                "<b>Intinya:</b> Masukkan profil 1 pelanggan baru, lalu sistem langsung menentukan dia masuk segmen mana dan apa aksi retensinya.",
                "<b>Cara Kerja:</b> Sistem menghitung <b>Jarak Huang</b> (jarak angka + penalti beda kategori) ke 4 prototipe. <b>Jarak terpendek = segmen paling mirip.</b>",
            ],
        )

        # Langkah 1: Pilih contoh cepat (Preset) atau isi manual
        section_header("Langkah 1: Pilih Contoh Cepat atau Atur Profil Pelanggan")
        p1, p2, p3 = st.columns(3, gap="small")
        p1.button(
            "Contoh: Baru Fiber Rawan",
            key="preset_risk",
            type="secondary",
            use_container_width=True,
            on_click=apply_sim_preset,
            args=(
                {
                    "sim_internet": "Fiber optic",
                    "sim_tenure": 4,
                    "sim_monthly": 89.5,
                    "sim_addons": 1,
                    "sim_senior": "No",
                    "sim_partner": "No",
                    "sim_dependents": "No",
                    "sim_paperless": "Yes",
                    "sim_contract": "Month-to-month",
                    "sim_payment": "Electronic check",
                },
            ),
        )
        p2.button(
            "Contoh: Baru Hemat Non-Internet",
            key="preset_hemat",
            type="secondary",
            use_container_width=True,
            on_click=apply_sim_preset,
            args=(
                {
                    "sim_internet": "No",
                    "sim_tenure": 6,
                    "sim_monthly": 20.5,
                    "sim_addons": 0,
                    "sim_senior": "No",
                    "sim_partner": "No",
                    "sim_dependents": "No",
                    "sim_paperless": "No",
                    "sim_contract": "Month-to-month",
                    "sim_payment": "Mailed check",
                },
            ),
        )
        p3.button(
            "Contoh: Pelanggan Loyal VIP",
            key="preset_vip",
            type="secondary",
            use_container_width=True,
            on_click=apply_sim_preset,
            args=(
                {
                    "sim_internet": "Fiber optic",
                    "sim_tenure": 62,
                    "sim_monthly": 96.0,
                    "sim_addons": 5,
                    "sim_senior": "No",
                    "sim_partner": "Yes",
                    "sim_dependents": "No",
                    "sim_paperless": "Yes",
                    "sim_contract": "Two year",
                    "sim_payment": "Credit card (automatic)",
                },
            ),
        )

        opsi = {c: sorted(DF[c].unique()) for c in CAT_COLS}
        with workspace_container("sim_form"):
            f1, f2, f3 = st.columns(3, gap="large")
            with f1:
                st.markdown("**1. Data Pemakaian (Numerik)**")
                tenure = st.slider("Lama Langganan (bulan)", 0, 72, key="sim_tenure")
                monthly = st.slider("Tagihan Bulanan ($)", 18.0, 120.0, step=0.5, key="sim_monthly")
                internet_cur = st.session_state["sim_internet"]
                if internet_cur == "No":
                    st.slider("Jumlah Add-Ons", 0, 6, 0, disabled=True, key="addons_locked_ui")
                    addons = 0
                    st.caption("Terkunci di 0 karena tanpa internet.")
                else:
                    addons = st.slider("Jumlah Add-Ons", 0, 6, key="sim_addons")
            with f2:
                st.markdown("**2. Paket & Pembayaran**")
                internet = st.selectbox("InternetService", opsi["InternetService"], key="sim_internet")
                if internet == "No":
                    addons = 0
                contract = st.selectbox("Contract", opsi["Contract"], key="sim_contract")
                payment = st.selectbox("PaymentMethod", opsi["PaymentMethod"], key="sim_payment")
                if internet == "No" and monthly > 30.0:
                    st.warning("Info: pelanggan tanpa internet umumnya bertagihan $18 sampai $27/bln.")
            with f3:
                st.markdown("**3. Profil Demografi**")
                c_a, c_b = st.columns(2)
                senior = c_a.selectbox("SeniorCitizen", opsi["SeniorCitizen"], key="sim_senior")
                partner = c_b.selectbox("Partner", opsi["Partner"], key="sim_partner")
                dependents = c_a.selectbox("Dependents", opsi["Dependents"], key="sim_dependents")
                paperless = c_b.selectbox("PaperlessBilling", opsi["PaperlessBilling"], key="sim_paperless")
                gamma = st.slider(
                    "Bobot Kategori (Gamma)",
                    0.0,
                    3.0,
                    step=0.05,
                    key="sim_gamma",
                    help="0 = hanya angka, 0.5 = seimbang (default model), >1 = makin dominan kategori.",
                )

        # Hitung Jarak Huang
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
        match_count = len(CAT_COLS) - mism_count
        d_num = ((CENT_Z - x_z) ** 2).sum(axis=1)
        d_cat = gamma * mism_count
        d_tot = d_num + d_cat
        win = int(np.argmin(d_tot))
        win_final = int(np.argmin(d_num + float(ART["final_gamma"]) * mism_count))
        info = PERSONA[win]
        hist_churn = DF.loc[DF["Cluster"] == win, "Churn_Flag"].mean() * 100
        win_accent = COLOR[win]
        win_pill_txt = "#0A0C12" if win_accent in ["#F59E0B", "#FACC15", "#FDE047"] else "#FFFFFF"
        win_svg = get_persona_illustration(info["persona"], info.get("internet_mode", internet), win_accent, size=68)

        # Langkah 2: Jawaban Inti (1 Kartu Verdict Jelas + 3 KPI Ringkas)
        section_header("Langkah 2: Hasil Prediksi Segmen & Rekomendasi Aksi")
        render_html(
            f"""
            <div class="verdict-card" style="background:linear-gradient(135deg, {win_accent}22 0%, rgba(16,20,30,0.92) 60%); border:1px solid {win_accent}66;">
                {win_svg}
                <div class="verdict-main">
                    <div class="verdict-kicker" style="color:{win_accent};">PELANGGAN INI PALING MIRIP DENGAN SEGMEN</div>
                    <div class="verdict-title">K{win} | {html.escape(info['persona'])}</div>
                    <p class="verdict-action"><b style="color:{win_accent};">Aksi Disarankan:</b> {html.escape(shorten_strategy(info['strategi']))}</p>
                </div>
                <span class="pill-tag" style="background:{win_accent};color:{win_pill_txt};font-size:0.76rem;padding:6px 14px;">Prioritas {info['prioritas']} | {html.escape(info['risiko'])}</span>
            </div>
            """
        )

        render_animated_kpis(
            [
                {
                    "label": "Risiko Churn Segmen Ini",
                    "target": round(float(hist_churn), 1),
                    "decimals": 1,
                    "prefix": "",
                    "suffix": "%",
                    "sub": f"Baseline keseluruhan {BASELINE:.1f}%",
                    "accent": win_accent,
                    "badge": info["risiko"].upper(),
                },
                {
                    "label": "Jarak Terdekat (Menang)",
                    "target": round(float(d_tot[win]), 3),
                    "decimals": 3,
                    "prefix": "",
                    "suffix": "",
                    "sub": f"Angka {d_num[win]:.2f} + Kategori {d_cat[win]:.2f}",
                    "accent": GOLD,
                    "badge": f"KLASTER K{win}",
                },
                {
                    "label": "Kecocokan Kategori",
                    "target": int(match_count[win]),
                    "decimals": 0,
                    "prefix": "",
                    "suffix": f" / {len(CAT_COLS)}",
                    "sub": f"{int(mism_count[win])} atribut berbeda (gamma = {gamma:.2f})",
                    "accent": ORANGE,
                    "badge": "COCOK",
                },
            ],
            height=148,
        )

        if win != win_final:
            arah = "besar" if gamma > ART["final_gamma"] else "kecil"
            dominan = "kategorik" if gamma > ART["final_gamma"] else "numerik"
            st.warning(
                f"Dengan gamma = {gamma:.2f}, hasil bergeser dari K{win_final} (gamma default {ART['final_gamma']}) "
                f"ke K{win} karena komponen {dominan} diberi bobot lebih {arah}."
            )

        # Langkah 3: Penjelasan Visual Mengapa Menang
        section_header("Langkah 3: Kenapa Masuk Segmen Ini? (Perbandingan Jarak ke 4 Prototipe)")
        dist = pd.DataFrame(
            {
                "Cluster": list(range(len(d_tot))),
                "Segmen": [LABEL[c] for c in range(len(d_tot))],
                "Numerik": d_num,
                "Kategorik": d_cat,
                "Total": d_tot,
                "Mismatch": mism_count,
                "Match": match_count,
            }
        ).sort_values("Total", ascending=False)

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Numerik"],
                orientation="h",
                name="Jarak Angka (tenure, tagihan, add-ons)",
                marker=dict(color=ORANGE, line=dict(width=0)),
                customdata=np.stack([dist["Total"], dist["Kategorik"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Jarak Angka: <b>%{x:.3f}</b><br>"
                    "Jarak Kategori: %{customdata[1]:.3f}<br>"
                    "Total Jarak: <b>%{customdata[0]:.3f}</b>"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Kategorik"],
                orientation="h",
                name=f"Penalti Beda Kategori (gamma = {gamma:.2f})",
                marker=dict(color=GOLD, line=dict(width=0)),
                text=dist.apply(lambda r: f"Total {r['Total']:.2f}  {'<-- TERDEKAT' if r['Cluster'] == win else ''}", axis=1),
                textposition="outside",
                textfont=dict(color=TEXT_MAIN, size=11),
                customdata=np.stack([dist["Total"], dist["Match"], dist["Mismatch"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Penalti Kategori: <b>%{x:.3f}</b><br>"
                    "Cocok: %{customdata[1]} dari 7 (beda %{customdata[2]})<br>"
                    "Total Jarak: <b>%{customdata[0]:.3f}</b>"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_xaxes(range=[0, max(float(d_tot.max()) * 1.38, 1.0)])
        fig.update_layout(
            barmode="stack",
            bargap=0.32,
            title="Batang Paling Pendek = Prototipe Paling Mirip dengan Pelanggan Baru",
            xaxis_title="Total Jarak Huang (Makin Kecil Makin Mirip)",
        )
        show(fig, 345, legend_top=True)

        with st.expander(f"Lihat Detail Hitungan Rumus Huang ke Prototipe K{win}"):
            t_cat, t_num = st.columns(2, gap="large")
            with t_cat:
                tr = pd.DataFrame(
                    {
                        "Atribut": CAT_COLS,
                        "Input": x_cat,
                        f"Prototipe K{win}": CENT_CAT[win],
                        "Status": np.where(mism[win] == 0, "Cocok (0)", "Beda (1)"),
                    }
                )
                st.markdown("**Pencocokan 7 Atribut Kategorik**")
                st.dataframe(tr, width="stretch", hide_index=True)
            with t_num:
                nz = pd.DataFrame(
                    {
                        "Fitur": NUM_COLS,
                        "Input": x_num,
                        f"Rata-rata K{win}": CENT_Z[win] * NUM_STDS.values + NUM_MEANS.values,
                        "Jarak (z-q)^2": (x_z - CENT_Z[win]) ** 2,
                    }
                )
                st.markdown("**Jarak 3 Fitur Numerik (Terstandar)**")
                st.dataframe(
                    nz.style.format({c: "{:.2f}" for c in nz.columns if c != "Fitur"}),
                    width="stretch",
                    hide_index=True,
                )

        render_step_footer(
            2,
            None,
            "Simulasi selesai. Klik salah satu tombol contoh cepat di atas atau ubah profil untuk melihat perubahan segmen secara langsung.",
        )


# ==============================================================================
# FOOTER CREDIT
# ==============================================================================
render_html(
    """
    <div class="footer-bar">
        <div><strong>Telco Customer Churn Intelligence</strong> | Data Mining and Visualization</div>
        <div><strong>Baiq Bening Rahmadiani (5003241094)</strong></div>
    </div>
    """
)
