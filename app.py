"""
Dashboard Segmentasi Pelanggan Telco dengan K-Prototypes
Baiq Bening Rahmadiani | NRP 5003241094

Jalankan notebook `telco_kprototypes_analysis.ipynb` sampai selesai terlebih dahulu
agar keempat artefak terbentuk, lalu jalankan:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from plotly.subplots import make_subplots

st.set_page_config(page_title="Segmentasi Telco | K-Prototypes", page_icon="📶", layout="wide")

BASE = Path(__file__).parent
FILES = {
    "artefak": BASE / "telco_kproto_artefak.joblib",
    "data": BASE / "telco_clustered_data.csv",
    "k_eval": BASE / "telco_k_eval.csv",
    "gamma_eval": BASE / "telco_gamma_eval.csv",
}
RISK_COLORS = ["#c0392b", "#e67e22", "#2e86c1", "#27ae60", "#8e44ad", "#7f8c8d"]
CHURN_COLORS = {"No": "#2e86c1", "Yes": "#c0392b"}
BULAN = [6, 12, 24, 36, 48, 60]
PLOT_CFG = {"displaylogo": False}

# Kunci warna teks agar tetap terbaca baik di Light Mode maupun Dark Mode
st.markdown(
    """
    <style>
    .kartu {border:1px solid #e5e7eb;border-radius:12px;padding:14px 16px;background:#ffffff;color:#111827;height:100%;}
    .kartu h4 {margin:0 0 4px 0;font-size:1.02rem;color:#111827;}
    .kartu .sub {color:#4b5563;font-size:0.82rem;margin-bottom:8px;}
    .kartu .isi {font-size:0.86rem;line-height:1.45;color:#1f2937;}
    .pill {display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.75rem;color:#fff;margin-right:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- data
missing = [str(p.name) for p in FILES.values() if not p.exists()]
if missing:
    st.error("Artefak belum lengkap: " + ", ".join(missing))
    st.info(
        "Jalankan notebook `telco_kprototypes_analysis.ipynb` sampai sel terakhir, "
        "lalu letakkan keempat file artefak di folder yang sama dengan app.py."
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
ORDER = sorted(PERSONA, key=lambda c: PERSONA[c]["prioritas"])  # urut dari risiko tertinggi
COLOR = {c: RISK_COLORS[i % len(RISK_COLORS)] for i, c in enumerate(ORDER)}
LABEL = {c: f"K{c} · {PERSONA[c]['persona']}" for c in ORDER}
COLOR_BY_LABEL = {LABEL[c]: COLOR[c] for c in ORDER}
BASELINE = DF["Churn_Flag"].mean() * 100
DF["Segmen"] = DF["Cluster"].map(LABEL)


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}"


def show(fig, height=None):
    if height:
        fig.update_layout(height=height)
    fig.update_layout(
        margin=dict(l=10, r=10, t=50, b=10),
        template="plotly_white",
        font=dict(size=12),
        legend_title_text="",
    )
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🔎 Filter Global")
    f_contract = st.multiselect("Contract", sorted(DF["Contract"].unique()), default=sorted(DF["Contract"].unique()))
    f_internet = st.multiselect(
        "InternetService", sorted(DF["InternetService"].unique()), default=sorted(DF["InternetService"].unique())
    )
    f_senior = st.multiselect("SeniorCitizen", ["No", "Yes"], default=["No", "Yes"])
    f_segmen = st.multiselect("Cluster / Persona", [LABEL[c] for c in ORDER], default=[LABEL[c] for c in ORDER])

    FDF = DF[
        DF["Contract"].isin(f_contract)
        & DF["InternetService"].isin(f_internet)
        & DF["SeniorCitizen"].isin(f_senior)
        & DF["Segmen"].isin(f_segmen)
    ]
    st.metric(
        "Pelanggan yang ditampilkan",
        f"{len(FDF):,}",
        f"{len(FDF) / len(DF) * 100:.1f}% dari total",
        delta_color="off",
    )
    st.caption("Filter berlaku untuk Tab 1 dan Tab 3. Tab 2 dan Tab 4 memakai seluruh data model.")

    st.divider()
    st.header("⚙️ Model Aktif")
    c1, c2 = st.columns(2)
    c1.metric("k", ART["final_k"])
    c2.metric("γ (gamma)", ART["final_gamma"])
    c1.metric("Init", ART["final_init"])
    c2.metric("Gower Silhouette", f"{ART['final_silhouette']:.4f}")
    st.metric("Cost akhir (cost_)", f"{ART['final_cost']:,.2f}")
    st.caption("Baiq Bening Rahmadiani · NRP 5003241094")

if FDF.empty:
    st.warning("Tidak ada pelanggan yang cocok dengan kombinasi filter. Longgarkan filter di sidebar.")
    st.stop()

st.title("📶 Segmentasi Pelanggan Telco dengan K-Prototypes")
st.caption(
    "Analisis klaster data campuran (numerik + kategorik) pada dataset Telco Customer Churn · "
    "Churn dipakai sebagai validasi eksternal, bukan fitur clustering."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Data Audit & EDA",
        "🧪 Lab Evaluasi k, γ & Init",
        "🧩 Prototipe, Persona & Survival",
        "🧮 Simulator Segmen",
    ]
)

# ============================================================================= TAB 1
with tab1:
    churn_rate = FDF["Churn_Flag"].mean() * 100
    mrr = FDF["MonthlyCharges"].sum()
    risk = FDF.loc[FDF["Churn_Flag"] == 1, "MonthlyCharges"].sum()
    avg_yes = FDF.loc[FDF["Churn_Flag"] == 1, "MonthlyCharges"].mean()
    avg_no = FDF.loc[FDF["Churn_Flag"] == 0, "MonthlyCharges"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pelanggan", f"{len(FDF):,}")
    k2.metric("Churn Rate", f"{churn_rate:.2f}%", f"{churn_rate - BASELINE:+.2f} pp vs baseline", delta_color="inverse")
    k3.metric(
        "Monthly Revenue at Risk",
        fmt_usd(risk),
        f"{(risk / mrr * 100) if mrr else 0:.2f}% dari MRR",
        delta_color="off",
    )
    k4.metric(
        "Avg Monthly (Churn)",
        fmt_usd(avg_yes) if pd.notna(avg_yes) else "-",
        f"vs {fmt_usd(avg_no)} (Stay)" if pd.notna(avg_no) else "-",
        delta_color="off",
    )

    st.subheader("Simpson's Paradox pada Total_AddOns")
    mode = st.radio("Populasi", ["Khusus Pelanggan Internet", "Semua Pelanggan"], horizontal=True)
    base = FDF[FDF["InternetService"] != "No"] if mode == "Khusus Pelanggan Internet" else FDF
    if base.empty:
        st.info("Tidak ada pelanggan internet pada filter ini.")
    else:
        sp = (
            base.groupby("Total_AddOns")
            .agg(Jumlah=("Churn_Flag", "size"), Churn=("Churn_Flag", "mean"))
            .reset_index()
        )
        sp["Churn"] *= 100
        fig = px.bar(
            sp,
            x="Total_AddOns",
            y="Churn",
            text=sp["Churn"].map(lambda v: f"{v:.1f}%"),
            hover_data={"Jumlah": True},
            color_discrete_sequence=["#c0392b" if mode.startswith("Khusus") else "#7f8c8d"],
            labels={"Churn": "Churn rate (%)"},
            title=f"Churn rate per jumlah add-on · {mode}",
        )
        fig.update_xaxes(dtick=1)
        show(fig, 380)
        no_net = DF[DF["InternetService"] == "No"]
        st.caption(
            f"Pada dataset penuh, kelompok 0 add-on bercampur dengan {len(no_net):,} pelanggan tanpa internet "
            f"(churn {no_net['Churn_Flag'].mean() * 100:.1f}%) sehingga churn-nya tampak rendah. "
            "Setelah dibatasi ke pelanggan internet, churn justru tertinggi pada 0 add-on dan turun konsisten "
            "seiring bertambahnya add-on."
        )

    c1, c2 = st.columns([1.4, 1])
    with c1:
        hm = FDF.pivot_table(index="Contract", columns="PaymentMethod", values="Churn_Flag", aggfunc="mean") * 100
        fig = px.imshow(
            hm.round(1),
            text_auto=".1f",
            color_continuous_scale="Reds",
            aspect="auto",
            labels=dict(color="Churn (%)"),
            title="Churn rate (%) · Contract × PaymentMethod",
        )
        show(fig, 380)
    with c2:
        it = (
            FDF[FDF["InternetService"] != "No"]
            .groupby(["InternetService", "TechSupport"])["Churn_Flag"]
            .mean()
            .mul(100)
            .reset_index()
        )
        if it.empty:
            st.info("Tidak ada pelanggan internet pada filter ini.")
        else:
            fig = px.bar(
                it,
                x="InternetService",
                y="Churn_Flag",
                color="TechSupport",
                barmode="group",
                text=it["Churn_Flag"].map(lambda v: f"{v:.1f}%"),
                color_discrete_map={"No": "#c0392b", "Yes": "#27ae60"},
                labels={"Churn_Flag": "Churn rate (%)"},
                title="Churn rate · InternetService × TechSupport",
            )
            show(fig, 380)

    st.subheader("Distribusi fitur numerik clustering")
    cols = st.columns(3)
    for col, var in zip(cols, NUM_COLS):
        with col:
            fig = px.histogram(
                FDF,
                x=var,
                color="Churn",
                barmode="overlay",
                histnorm="percent",
                opacity=0.6,
                nbins=None if var == "Total_AddOns" else 30,
                color_discrete_map=CHURN_COLORS,
                title=var,
            )
            if var == "Total_AddOns":
                fig.update_traces(xbins=dict(start=-0.5, end=6.5, size=1))
                fig.update_xaxes(dtick=1)
            show(fig, 300)

    with st.expander("📋 Ringkasan audit data & alasan seleksi 10 fitur"):
        st.markdown(
            f"""
**Audit data**
- 7.043 baris × 21 kolom, **0 duplikat** `customerID`.
- `TotalCharges` terbaca sebagai teks; **11 baris** berisi spasi kosong dan seluruhnya ber-`tenure = 0`
  (pelanggan baru yang belum ditagih). Nilainya diubah ke numerik lalu diisi **0**, tidak dibuang.
- `Billing_Diff = TotalCharges − tenure × MonthlyCharges` kecil dan acak, dengan korelasi
  `TotalCharges` vs `tenure × MonthlyCharges` sebesar **r = 0,9996**. Nilai ekstrem adalah variasi tagihan
  yang sah, bukan kesalahan input, sehingga tidak ada penghapusan outlier IQR.
- `SeniorCitizen` diubah ke label `No`/`Yes`; `Total_AddOns` (0–6) dihitung sebelum `No internet service`
  dan `No phone service` direkode menjadi `No`.

**Fitur clustering (10 fitur diseleksi secara unsupervised)**
- Numerik (z-score populasi, `ddof=0`): `{', '.join(NUM_COLS)}`
- Kategorik: `{', '.join(CAT_COLS)}`

**Fitur yang dikeluarkan**
| Fitur | Alasan |
|---|---|
| `customerID` | Identitas unik, tidak bermakna sebagai jarak |
| `Churn` | Target bisnis; hanya untuk validasi eksternal pasca-klaster |
| `TotalCharges` | Hampir identik dengan `tenure × MonthlyCharges` (r = 0,9996); mencegah penghitungan ganda di jarak Euclidean |
| `gender` | Distribusi nyaris seragam 50:50 dan bukan dasar diferensiasi paket layanan |
| `PhoneService` | Varians sangat rendah (90,3% pelanggan menjawab `Yes`), daya pembeda klaster minimal |
| `MultipleLines` | Bergantung secara struktural pada `PhoneService` dan dampaknya sudah tercermin pada `MonthlyCharges` |
| 6 add-on | Diringkas menjadi `Total_AddOns` agar 16 variabel kategorik tidak mendominasi fitur numerik |
| `Charge_Shock_Ratio` | Rata-rata 1,002 (bertahan) vs 1,003 (churn); tidak punya daya pembeda |
"""
        )

# ============================================================================= TAB 2
with tab2:
    fk = ART["final_k"]
    st.subheader("Pemilihan jumlah klaster (k = 2…6, γ = 0,5, init Cao)")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(
            go.Scatter(
                x=K_EVAL["k"],
                y=K_EVAL["Cost"],
                mode="lines+markers",
                line=dict(color="#2c3e50", width=3),
                marker=dict(size=9),
                name="Cost",
            )
        )
        row = K_EVAL[K_EVAL["k"] == fk]
        if not row.empty:
            fig.add_annotation(
                x=fk,
                y=float(row["Cost"].iloc[0]),
                text=f"k terpilih = {fk}",
                showarrow=True,
                arrowhead=2,
                ax=40,
                ay=-40,
                font=dict(color="#c0392b"),
            )
        fig.update_layout(title="Elbow Curve (Cost K-Prototypes)", xaxis_title="k", yaxis_title="Cost")
        fig.update_xaxes(dtick=1)
        show(fig, 380)
    with c2:
        fig = go.Figure(
            go.Scatter(
                x=K_EVAL["k"],
                y=K_EVAL["Gower_Silhouette"],
                mode="lines+markers",
                line=dict(color="#16a085", width=3),
                marker=dict(size=9),
                name="Silhouette",
            )
        )
        if not row.empty:
            fig.add_annotation(
                x=fk,
                y=float(row["Gower_Silhouette"].iloc[0]),
                text=f"k terpilih = {fk}",
                showarrow=True,
                arrowhead=2,
                ax=40,
                ay=40,
                font=dict(color="#c0392b"),
            )
        fig.update_layout(title="Gower Silhouette (sampel n = 2.000)", xaxis_title="k", yaxis_title="Silhouette")
        fig.update_xaxes(dtick=1)
        show(fig, 380)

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
        "Meski k = 5 mencatat Gower Silhouette sedikit lebih tinggi (0,1896) daripada k = 4 (0,1736), "
        "penurunan cost sudah melandai setelah k = 4 (12,8% → 8,7%). Pemilihan k = 4 mengutamakan parsimoni "
        "dan struktur kuadran 2×2 yang bersih untuk aksi retensi."
    )

    st.subheader(f"Sensitivitas bobot γ (k = {fk}, init Cao)")
    gcao = G_EVAL[G_EVAL["init"] == "Cao"].sort_values("gamma")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=gcao["gamma"].astype(str),
            y=gcao["Churn_Spread_%"],
            name="Churn Spread (%)",
            marker_color="#f5b041",
            text=gcao["Churn_Spread_%"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=gcao["gamma"].astype(str),
            y=gcao["Gower_Silhouette"],
            name="Gower Silhouette",
            mode="lines+markers",
            line=dict(color="#16a085", width=3),
            marker=dict(size=9),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Churn Spread (%)", secondary_y=False)
    fig.update_yaxes(title_text="Gower Silhouette", secondary_y=True)
    fig.update_layout(title="Silhouette naik bersama γ, sedangkan pemisahan churn tetap stabil", xaxis_title="γ")
    show(fig, 400)
    st.caption(
        "Catatan: Gower Silhouette naik seiring γ karena jarak Gower memberi bobot 7/10 pada fitur kategorik. "
        "Bobot γ = 0,5 dipilih sesuai panduan Huang (1997) agar kontribusi numerik dan kategorik seimbang."
    )

    st.subheader("Perbandingan inisialisasi Cao vs Huang (γ = 0,5)")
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
            f"Selisih cost Cao dan Huang hanya {d_cost:,.4f} dengan silhouette identik dan rentang churn yang "
            "praktis sama. Kedua inisialisasi mencapai solusi serupa sehingga hasil klaster tidak bergantung "
            "pada titik awal. Cao dipilih karena deterministik (berbasis densitas) dan mudah direproduksi."
        )

# ============================================================================= TAB 3
with tab3:
    st.subheader("Kartu persona klaster")
    if len(FDF) < len(DF):
        st.info(
            "Filter sidebar sedang aktif: angka ukuran, rata-rata, modus, dan churn pada kartu di bawah "
            "mencerminkan subpopulasi terfilter, sedangkan nama persona, tingkat risiko, dan strategi "
            "merujuk pada prototipe model penuh."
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

    cards = st.columns(min(len(show_order), 4))
    for i, c in enumerate(show_order):
        info, v = PERSONA[c], valid.loc[c]
        modes = FDF[FDF["Cluster"] == c][CAT_COLS].mode().iloc[0]
        delta = v["Churn"] - BASELINE
        with cards[i % len(cards)]:
            st.markdown(
                f"""
<div class="kartu" style="border-top:5px solid {COLOR[c]}">
<h4>K{c} · {info['persona']}</h4>
<div class="sub"><span class="pill" style="background:{COLOR[c]}">Prioritas {info['prioritas']}</span>{info['risiko']}</div>
<div class="isi">
<b>Ukuran:</b> {int(v['N']):,} pelanggan ({v['N'] / len(FDF) * 100:.1f}%)<br>
<b>Churn:</b> {v['Churn']:.1f}% ({delta:+.1f} pp vs baseline {BASELINE:.1f}%)<br>
<b>MRR at Risk:</b> {fmt_usd(v['Risk'])}<br>
<b>Rata-rata:</b> tenure {v['Tenure']:.1f} bln · ${v['Monthly']:.2f}/bln · {v['AddOns']:.2f} add-on<br>
<b>Modus:</b> {modes['Contract']}, {modes['InternetService']}, {modes['PaymentMethod']},
Partner {modes['Partner']}, Dependents {modes['Dependents']}<br><br>
<b>Strategi:</b> {info['strategi']}
</div></div>""",
                unsafe_allow_html=True,
            )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        z = FDF[NUM_COLS].sub(NUM_MEANS).div(NUM_STDS).assign(Segmen=FDF["Segmen"]).groupby("Segmen").mean()
        snake = z.reset_index().melt(id_vars="Segmen", var_name="Fitur", value_name="Rata-rata z")
        fig = px.line(
            snake,
            x="Fitur",
            y="Rata-rata z",
            color="Segmen",
            markers=True,
            color_discrete_map=COLOR_BY_LABEL,
            title="Snake plot · profil z-score fitur numerik",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="grey")
        fig.update_traces(line=dict(width=3), marker=dict(size=9))
        show(fig, 420)
    with c2:
        samp = FDF.sample(min(len(FDF), 3000), random_state=42)
        fig = px.scatter(
            samp,
            x="tenure",
            y="MonthlyCharges",
            color="Segmen",
            opacity=0.55,
            color_discrete_map=COLOR_BY_LABEL,
            hover_data=["Contract", "InternetService", "Churn"],
            title=f"tenure vs MonthlyCharges (sampel {len(samp):,})",
        )
        fig.update_traces(marker=dict(size=6))
        show(fig, 420)

    vplot = valid.reset_index()
    vplot["Segmen"] = vplot["Cluster"].map(LABEL)
    vplot = vplot.set_index("Cluster").loc[show_order].reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            vplot,
            x="Segmen",
            y="Churn",
            color="Segmen",
            color_discrete_map=COLOR_BY_LABEL,
            text=vplot["Churn"].map(lambda v: f"{v:.1f}%"),
            title="Churn rate (%) per klaster",
        )
        fig.add_hline(y=BASELINE, line_dash="dash", line_color="black", annotation_text=f"Baseline {BASELINE:.1f}%")
        fig.update_layout(showlegend=False, xaxis_title="")
        show(fig, 400)
    with c2:
        fig = px.bar(
            vplot,
            x="Segmen",
            y="Risk",
            color="Segmen",
            color_discrete_map=COLOR_BY_LABEL,
            text=vplot["Risk"].map(lambda v: f"${v:,.0f}"),
            title="Monthly Revenue at Risk ($) per klaster",
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="USD / bulan")
        show(fig, 400)

    st.subheader("Survival analysis (Kaplan-Meier) antar klaster")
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
                y=np.r_[ci.iloc[:, 1].values, ci.iloc[:, 0].values[::-1]],
                fill="toself",
                fillcolor=f"rgba{rgb + (0.15,)}",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                line_shape="hv",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=sf.iloc[:, 0].values,
                mode="lines",
                line_shape="hv",
                line=dict(color=COLOR[c], width=3),
                name=LABEL[c],
            )
        )
        row = {"Segmen": LABEL[c]}
        row.update({f"Bulan {b}": float(kmf.predict(b)) if b <= d["tenure"].max() else np.nan for b in BULAN})
        med = kmf.median_survival_time_
        row["Median Survival"] = (
            f"tidak tercapai (tenure maks {int(d['tenure'].max())})" if np.isinf(med) else f"{med:.0f} bulan"
        )
        surv_rows.append(row)
    fig.update_layout(
        title="Peluang tetap berlangganan menurut tenure",
        xaxis_title="tenure (bulan)",
        yaxis_title="S(t)",
        yaxis_range=[0, 1.02],
    )
    show(fig, 450)

    if FDF["Cluster"].nunique() >= 2:
        lr = multivariate_logrank_test(FDF["tenure"], FDF["Cluster"], FDF["Churn_Flag"])
        m1, m2 = st.columns(2)
        m1.metric("Log-Rank Statistic", f"{lr.test_statistic:,.2f}")
        m2.metric("p-value", "< 1e-300" if lr.p_value == 0 else f"{lr.p_value:.2e}")
    else:
        st.info("Uji log-rank memerlukan minimal dua klaster pada filter aktif.")

    surv_df = pd.DataFrame(surv_rows)
    st.dataframe(
        surv_df.style.format({f"Bulan {b}": "{:.1%}" for b in BULAN}, na_rep="– (di luar data)"),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Catatan metodologis: Karena `tenure` ikut menjadi fitur clustering, jarak ekstrem antara kelompok "
        "Pendatang Baru dan Loyalis bersifat sebagian struktural (selection/immortal time bias). "
        "Fokuskan perbandingan pada kelompok tenure sebanding (mis. Pendatang Baru Premium vs Hemat). "
        "Sel kosong berarti bulan tersebut melebihi tenure maksimum klaster sehingga tidak diekstrapolasi."
    )

    st.subheader("Daftar pelanggan aktif di klaster paling berisiko")
    top = show_order[0]
    aktif = FDF[(FDF["Cluster"] == top) & (FDF["Churn"] == "No")]
    st.caption(
        f"Klaster {LABEL[top]} memiliki churn tertinggi. Berikut {len(aktif):,} pelanggan yang masih aktif "
        "dan layak diprioritaskan tim retensi (diurutkan dari MonthlyCharges tertinggi)."
    )
    kolom = [
        "customerID", "tenure", "MonthlyCharges", "Total_AddOns", "Contract",
        "InternetService", "TechSupport", "PaymentMethod", "AutoPay_Flag", "Tenure_Group",
    ]
    aktif = aktif[kolom].sort_values("MonthlyCharges", ascending=False)
    st.dataframe(aktif, width="stretch", hide_index=True, height=320)
    st.download_button(
        "⬇️ Download CSV untuk tim retensi",
        aktif.to_csv(index=False).encode("utf-8"),
        file_name=f"pelanggan_aktif_berisiko_K{top}.csv",
        mime="text/csv",
    )

# ============================================================================= TAB 4
with tab4:
    st.subheader("Kalkulator jarak Huang ke setiap prototipe klaster")
    st.caption(
        "d(x, q) = Σ (zᵣ − qᵣ)² + γ · Σ δ(xₛ, qₛ). Fitur numerik distandardisasi dengan mean dan "
        "simpangan baku populasi yang sama seperti saat pelatihan."
    )

    left, right = st.columns([1, 1.5])
    opsi = {c: sorted(DF[c].unique()) for c in CAT_COLS}
    with left:
        st.markdown("**Profil pelanggan baru**")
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
                help="Terkunci ke 0 karena add-on memerlukan layanan internet.",
            )
            addons = 0
            st.caption("🔒 Total_AddOns dikunci ke 0 karena pelanggan tidak berlangganan internet.")
            if monthly > 30.0:
                st.warning("💡 Catatan: Di data historis, pelanggan tanpa internet umumnya bertagihan $18–$27/bln.")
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
            "γ simulasi",
            0.0,
            3.0,
            float(ART["final_gamma"]),
            step=0.05,
            help="Default = γ model final. Ubah untuk melihat pengaruh bobot kategorik.",
        )
        st.caption(
            "ℹ️ Prototipe klaster tetap memakai hasil pelatihan model; slider ini hanya mengubah bobot γ "
            "pada rumus jarak Huang."
        )

    # Susun vektor input berdasarkan nama kolom (aman dari perubahan urutan kolom di model)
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
    d_num = ((CENT_Z - x_z) ** 2).sum(axis=1)
    d_cat = gamma * mism.sum(axis=1)
    d_tot = d_num + d_cat
    win = int(np.argmin(d_tot))
    win_final = int(np.argmin(d_num + float(ART["final_gamma"]) * mism.sum(axis=1)))
    info = PERSONA[win]
    hist_churn = DF.loc[DF["Cluster"] == win, "Churn_Flag"].mean() * 100

    with right:
        st.markdown(
            f"""
<div class="kartu" style="border-left:6px solid {COLOR[win]}">
<h4>Klaster terdekat: K{win} · {info['persona']}</h4>
<div class="sub"><span class="pill" style="background:{COLOR[win]}">{info['risiko']}</span>
Prioritas {info['prioritas']}</div>
<div class="isi">
<b>Jarak total terkecil:</b> {d_tot[win]:.4f} (numerik {d_num[win]:.4f} + kategorik {d_cat[win]:.4f})<br>
<b>Churn historis segmen:</b> {hist_churn:.1f}% (baseline {BASELINE:.1f}%)<br><br>
<b>Rekomendasi aksi marketing:</b> {info['strategi']}
</div></div>""",
            unsafe_allow_html=True,
        )
        if win != win_final:
            st.warning(
                f"Dengan γ = {gamma:.2f}, klaster terdekat berpindah dari K{win_final} "
                f"(pada γ model = {ART['final_gamma']}) ke K{win}. Bobot γ yang lebih "
                f"{'besar' if gamma > ART['final_gamma'] else 'kecil'} membuat atribut "
                f"{'kategorik' if gamma > ART['final_gamma'] else 'numerik'} lebih menentukan."
            )

        dist = pd.DataFrame(
            {
                "Segmen": [LABEL[c] for c in range(len(d_tot))],
                "Komponen Numerik Σ(z − q)²": d_num,
                "Komponen Kategorik γ·Σδ": d_cat,
                "Total": d_tot,
            }
        ).sort_values("Total", ascending=False)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Komponen Numerik Σ(z − q)²"],
                orientation="h",
                name="Numerik Σ(z − q)²",
                marker_color="#2e86c1",
            )
        )
        fig.add_trace(
            go.Bar(
                y=dist["Segmen"],
                x=dist["Komponen Kategorik γ·Σδ"],
                orientation="h",
                name=f"Kategorik γ·Σδ (γ = {gamma:.2f})",
                marker_color="#f5b041",
                text=dist["Total"].map(lambda v: f"total {v:.3f}"),
                textposition="outside",
            )
        )
        fig.update_xaxes(range=[0, float(d_tot.max()) * 1.25])
        fig.update_layout(
            barmode="stack",
            title="Jarak Huang ke setiap prototipe (makin pendek makin dekat)",
            xaxis_title="Jarak",
            legend=dict(orientation="h", y=-0.2),
        )
        show(fig, 360)

        tr = pd.DataFrame(
            {
                "Atribut": CAT_COLS,
                "Input pelanggan": x_cat,
                f"Prototipe K{win}": CENT_CAT[win],
                "δ": mism[win],
            }
        )
        tr["Status"] = np.where(tr["δ"] == 0, "✅ cocok (δ = 0)", "❌ tidak cocok (δ = 1)")
        st.markdown(f"**Transparansi atribut kategorik terhadap prototipe K{win}**")
        st.dataframe(tr, width="stretch", hide_index=True)

        nz = pd.DataFrame(
            {
                "Fitur": NUM_COLS,
                "Input (asli)": x_num,
                "Input (z)": x_z,
                f"Prototipe K{win} (z)": CENT_Z[win],
                f"Prototipe K{win} (asli)": CENT_Z[win] * NUM_STDS.values + NUM_MEANS.values,
                "(z − q)²": (x_z - CENT_Z[win]) ** 2,
            }
        )
        st.dataframe(
            nz.style.format({c: "{:.3f}" for c in nz.columns if c != "Fitur"}),
            width="stretch",
            hide_index=True,
        )
