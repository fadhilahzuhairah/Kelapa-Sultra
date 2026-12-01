import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="Peta Kelapa Sultra",
    page_icon="🥥",
    layout="wide",
    initial_sidebar_state="expanded",
)

HIJAU, HIJAU_TUA, ORANYE, BIRU = "#2e7d32", "#14532d", "#f59e0b", "#2563eb"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: #f6f8f7; }
footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1300px; }

.hero {
  background: linear-gradient(135deg, #14532d 0%, #1f7a43 55%, #0f766e 100%);
  border-radius: 22px; padding: 34px 38px; color: #fff; margin-bottom: 22px;
  box-shadow: 0 12px 30px rgba(20,83,45,.22); position: relative; overflow: hidden;
}
.hero:after { content:"🥥"; position:absolute; right:30px; top:6px; font-size:130px; opacity:.13; }
.hero h1 { color:#fff !important; font-weight:800; font-size:2.05rem; margin:0 0 8px 0; letter-spacing:-.5px; }
.hero p { color:#d6f0de; margin:0 0 16px 0; font-size:1.02rem; max-width:760px; }
.chip { display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.25);
  padding:5px 13px; border-radius:999px; font-size:.78rem; font-weight:600; margin:0 8px 6px 0; }

.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:22px; }
.kpi { background:#fff; border-radius:16px; padding:18px 20px; border:1px solid #e6ece8;
  box-shadow:0 2px 10px rgba(16,24,20,.04); border-top:4px solid var(--accent); }
.kpi-l { font-size:.76rem; font-weight:600; text-transform:uppercase; letter-spacing:.6px; color:#6b7a72; }
.kpi-v { font-size:1.8rem; font-weight:800; color:#10271a; margin:4px 0 2px 0; line-height:1.15; }
.kpi-s { font-size:.78rem; color:#7d8b83; }

.card { background:#fff; border-radius:16px; padding:20px 22px; border:1px solid #e6ece8;
  box-shadow:0 2px 10px rgba(16,24,20,.04); margin-bottom:16px; }
.card h4 { margin:0 0 6px 0; font-weight:700; color:#10271a; }
.note { background:#fff8e6; border:1px solid #fde7a8; color:#7a5b00; border-radius:12px;
  padding:12px 16px; font-size:.88rem; margin-bottom:14px; }

div[data-baseweb="tab-list"] { gap:6px; background:#fff; padding:6px; border-radius:14px; border:1px solid #e6ece8; }
button[data-baseweb="tab"] { border-radius:10px !important; font-weight:600; padding:8px 18px; }
button[data-baseweb="tab"][aria-selected="true"] { background:#e7f4ec !important; color:#14532d !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none; }
section[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e6ece8; }
.stMetric { background:#fff; border-radius:14px; padding:14px 16px; border:1px solid #e6ece8; }
</style>
""",
    unsafe_allow_html=True,
)

# Semua file data berada sejajar dengan app.py di root repository
DATA = Path(__file__).resolve().parent


@st.cache_data
def load():
    cells = pd.read_csv(DATA / "cells.csv")
    imp = pd.read_csv(DATA / "importance.csv")
    kab = pd.read_csv(DATA / "ringkasan_kabupaten.csv")
    with open(DATA / "metrics.json") as f:
        met = json.load(f)
    with open(DATA / "kabupaten.geojson") as f:
        gj = json.load(f)
    perb = None
    if (DATA / "perbandingan_model.csv").exists():
        perb = pd.read_csv(DATA / "perbandingan_model.csv", index_col=0)
    return cells, met, imp, kab, gj, perb


def metrik(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    n = tp + tn + fp + fn
    if n == 0:
        return dict(tp=0, tn=0, fp=0, fn=0, oa=np.nan, ua=np.nan, pa=np.nan, f1=np.nan, kappa=np.nan)
    oa = (tp + tn) / n
    ua = tp / (tp + fp) if (tp + fp) else 0.0
    pa = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * ua * pa / (ua + pa) if (ua + pa) else 0.0
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (oa - pe) / (1 - pe) if pe != 1 else np.nan
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, oa=oa, ua=ua, pa=pa, f1=f1, kappa=kappa)


def fmt(x, p=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"


def kpi_html(items):
    out = ['<div class="kpi-grid">']
    for label, value, sub, accent in items:
        out.append(f'<div class="kpi" style="--accent:{accent}"><div class="kpi-l">{label}</div>'
                   f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>')
    out.append("</div>")
    return "".join(out)


def gaya(fig, h=360):
    fig.update_layout(
        template="plotly_white", font_family="Inter", height=h,
        margin=dict(l=10, r=10, t=44, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[HIJAU, ORANYE, BIRU, "#0f766e"], legend_title_text="",
    )
    return fig


try:
    cells, met, imp, kab_sum, geo_kab, perb = load()
except FileNotFoundError as e:
    st.error(
        f"Berkas data tidak ditemukan: {e}. "
        "Pastikan file tersebut sudah di-upload ke GitHub "
        "dan berada di folder yang sama dengan app.py."
    )
    st.stop()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 🥥 Peta Kelapa Sultra")
    st.caption("Atur filter, semua tab ikut berubah.")
    daftar_kab = ["Seluruh Sulawesi Tenggara"] + sorted(cells["kab"].unique().tolist())
    pilih_kab = st.selectbox("Wilayah", daftar_kab)
    thr = st.slider("Ambang probabilitas kelapa", 0.05, 0.95, float(met["threshold"]), 0.05,
                    help="Sel dengan probabilitas ≥ ambang dianggap kelapa. Naikkan untuk hasil lebih ketat.")
    st.caption(f"Ambang default dari notebook: **{met['threshold']:.2f}**")
    st.divider()
    st.caption("Sumber: Sentinel-2, DEM, label kelapa, BPS Sultra. Satuan analisis: sel ±1 km.")

semua = pilih_kab == "Seluruh Sulawesi Tenggara"
d = cells if semua else cells[cells["kab"] == pilih_kab]
pos = d[d["prob"] >= thr]
luas_est = len(pos) * met["mean_pos_ha"]
te = d[d["split"] == "test"]
mt = metrik(te["y"].values, (te["prob"].values >= thr).astype(int))

if semua:
    cakupan = 100 * met["n_valid"] / met["n_grid"]
else:
    r = kab_sum[kab_sum["Kabupaten/Kota"] == pilih_kab]
    cakupan = float(r["Cakupan (%)"].iloc[0]) if len(r) else np.nan

# ---------------- Hero ----------------
st.markdown(
    f"""<div class="hero"><h1>Klasifikasi &amp; Pemetaan Tanaman Kelapa</h1>
<p>Sebaran kelapa di Sulawesi Tenggara dari citra Sentinel-2 dan Random Forest, lengkap dengan evaluasi model dan perbandingan data BPS.</p>
<span class="chip">Random Forest</span><span class="chip">Sentinel-2</span><span class="chip">NDVI · GNDVI · EVI</span>
<span class="chip">Wilayah: {pilih_kab}</span></div>""",
    unsafe_allow_html=True,
)

t1, t2, t3, t4, t5 = st.tabs(["📊 Ringkasan", "🗺️ Peta", "🏝️ Kabupaten & BPS", "🧠 Model", "ℹ️ Tentang"])

# ---------------- Ringkasan ----------------
with t1:
    st.markdown(kpi_html([
        ("Estimasi luas kelapa", f"{luas_est:,.0f} ha", f"{len(pos):,} sel prediksi kelapa", HIJAU),
        ("Cakupan citra valid", f"{cakupan:.0f}%" if not np.isnan(cakupan) else "–", "bagian wilayah yang teramati", "#0f766e"),
        ("Overall Accuracy", fmt(mt["oa"]), "data uji", BIRU),
        ("Kappa", fmt(mt["kappa"]), "kesepakatan di luar kebetulan", ORANYE),
        ("F1 kelapa", fmt(mt["f1"]), f"PA {fmt(mt['pa'], 2)} · UA {fmt(mt['ua'], 2)}", HIJAU_TUA),
    ]), unsafe_allow_html=True)

    if not np.isnan(cakupan) and cakupan < 50:
        st.markdown('<div class="note">⚠️ Cakupan citra di wilayah ini kurang dari 50%, sehingga estimasi luas '
                    'cenderung lebih rendah dari kenyataan.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        top = kab_sum.sort_values("Luas prediksi (ha)", ascending=True).tail(12)
        fig = px.bar(top, x="Luas prediksi (ha)", y="Kabupaten/Kota", orientation="h",
                     title="Estimasi luas kelapa per kabupaten/kota (ambang default)",
                     color="Luas prediksi (ha)", color_continuous_scale=["#bfe3c8", HIJAU_TUA])
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(gaya(fig, 420), width="stretch")
    with c2:
        fig = px.histogram(d, x="prob", nbins=30, title="Sebaran probabilitas kelapa",
                           color_discrete_sequence=[HIJAU])
        fig.add_vline(x=thr, line_dash="dash", line_color=ORANYE, annotation_text="ambang")
        fig.update_layout(bargap=0.05, xaxis_title="Probabilitas", yaxis_title="Jumlah sel")
        st.plotly_chart(gaya(fig, 420), width="stretch")

# ---------------- Peta ----------------
with t2:
    k1, k2, k3 = st.columns([2, 2, 2])
    mode = k1.radio("Tampilan", ["Titik", "Heatmap", "Kolom 3D"], horizontal=True)
    sumber = k2.multiselect("Data", ["train", "test"], default=["train", "test"])
    maks = k3.slider("Maks. sel ditampilkan", 2000, 40000, 15000, 1000)

    dm = pos[pos["split"].isin(sumber)]
    if len(dm) > maks:
        dm = dm.sample(maks, random_state=0)
    dm = dm.copy()
    if len(dm):
        t = ((dm["prob"].values - thr) / max(1e-6, 1 - thr)).clip(0, 1)
        lo, hi = np.array([190, 230, 200]), np.array([20, 83, 45])
        warna = (lo[None, :] + (hi - lo)[None, :] * t[:, None]).astype(int)
        dm["color"] = [list(map(int, c)) + [210] for c in warna]
        dm["lbl"] = np.where(dm["y"] == 1, "Ya", "Tidak")
        dm["elev"] = dm["prob"] * 6000
        dm["probs"] = dm["prob"].round(3)

    pusat_lat = float(d["lat"].mean()) if len(d) else float(cells["lat"].mean())
    pusat_lon = float(d["lon"].mean()) if len(d) else float(cells["lon"].mean())
    view = pdk.ViewState(latitude=pusat_lat, longitude=pusat_lon,
                         zoom=7.1 if semua else 9, pitch=50 if mode == "Kolom 3D" else 0)

    layers = [pdk.Layer("GeoJsonLayer", data=geo_kab, stroked=True, filled=False,
                        get_line_color=[70, 80, 75, 170], line_width_min_pixels=1)]
    if len(dm):
        if mode == "Titik":
            layers.append(pdk.Layer("ScatterplotLayer", data=dm, get_position="[lon, lat]",
                                    get_fill_color="color", get_radius=480, radius_min_pixels=2,
                                    pickable=True, opacity=0.9))
        elif mode == "Heatmap":
            layers.append(pdk.Layer("HeatmapLayer", data=dm, get_position="[lon, lat]",
                                    get_weight="prob", radius_pixels=45, intensity=1.4, threshold=0.05))
        else:
            layers.append(pdk.Layer("ColumnLayer", data=dm, get_position="[lon, lat]", get_elevation="elev",
                                    elevation_scale=1, radius=420, get_fill_color="color",
                                    extruded=True, pickable=True))
    deck = pdk.Deck(
        layers=layers, initial_view_state=view, map_provider="carto", map_style="light",
        tooltip={"html": "<b>{kab}</b><br/>Probabilitas: {probs}<br/>Label kelapa: {lbl}",
                 "style": {"backgroundColor": "#14532d", "color": "white", "fontFamily": "Inter"}},
    )
    st.pydeck_chart(deck, height=600)
    st.caption(f"Menampilkan {len(dm):,} dari {len(pos):,} sel prediksi kelapa di wilayah terpilih. "
               "Warna makin gelap = probabilitas makin tinggi. Arahkan kursor ke titik untuk detail.")

# ---------------- Kabupaten & BPS ----------------
with t3:
    ada_bps = "Luas BPS (ha)" in kab_sum.columns and kab_sum["Luas BPS (ha)"].notna().any()
    if ada_bps:
        kb = kab_sum.dropna(subset=["Luas BPS (ha)"]).sort_values("Luas BPS (ha)", ascending=False)
        long = kb.melt(id_vars="Kabupaten/Kota", value_vars=["Luas BPS (ha)", "Luas prediksi (ha)"],
                       var_name="Sumber", value_name="Hektare")
        fig = px.bar(long, x="Kabupaten/Kota", y="Hektare", color="Sumber", barmode="group",
                     title="Luas tanaman kelapa: BPS vs estimasi klasifikasi",
                     color_discrete_map={"Luas BPS (ha)": ORANYE, "Luas prediksi (ha)": HIJAU})
        fig.update_layout(xaxis_title="")
        st.plotly_chart(gaya(fig, 400), width="stretch")
        if len(kb) >= 3:
            sp = kb["Luas BPS (ha)"].corr(kb["Luas prediksi (ha)"], method="spearman")
            pr = kb["Luas BPS (ha)"].corr(kb["Luas prediksi (ha)"])
            a, b, c = st.columns(3)
            a.metric("Korelasi Pearson", fmt(pr, 2)); b.metric("Korelasi Spearman (urutan)", fmt(sp, 2))
            c.metric("Jumlah kabupaten dibandingkan", len(kb))
        st.markdown('<div class="note">Selisih dengan BPS bukan sepenuhnya kesalahan model: BPS mencatat luas '
                    'tanaman dari survei/laporan, sedangkan hasil ini dari citra satelit dan hanya mencakup '
                    'area yang teramati.</div>', unsafe_allow_html=True)
    else:
        st.info("Data BPS belum tersedia, jadi perbandingan tidak ditampilkan.")

    kolom = {"Cakupan (%)": st.column_config.ProgressColumn("Cakupan (%)", min_value=0, max_value=100, format="%.0f")}
    for k_ in ["Luas prediksi (ha)", "Luas BPS (ha)", "Luas label, area valid (ha)", "Luas label, seluruh kab (ha)",
               "Selisih prediksi - BPS (ha)"]:
        if k_ in kab_sum.columns:
            kolom[k_] = st.column_config.NumberColumn(k_, format="%.0f")
    if "Selisih (%)" in kab_sum.columns:
        kolom["Selisih (%)"] = st.column_config.NumberColumn("Selisih (%)", format="%.1f")
    st.dataframe(kab_sum, column_config=kolom, hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh tabel (CSV)", kab_sum.to_csv(index=False).encode("utf-8"),
                       "ringkasan_kabupaten.csv", "text/csv")

# ---------------- Model ----------------
with t4:
    a, b = st.columns(2)
    with a:
        cm = np.array([[mt["tn"], mt["fp"]], [mt["fn"], mt["tp"]]])
        fig = px.imshow(cm, text_auto=",d", color_continuous_scale=["#eef7f0", HIJAU_TUA],
                        x=["Bukan kelapa", "Kelapa"], y=["Bukan kelapa", "Kelapa"],
                        labels=dict(x="Prediksi", y="Aktual", color="Sel"),
                        title=f"Confusion Matrix · data uji · {pilih_kab}")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(gaya(fig, 380), width="stretch")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision (UA)", fmt(mt["ua"], 3)); m2.metric("Recall (PA)", fmt(mt["pa"], 3))
        m3.metric("Omission error", fmt(1 - mt["pa"], 3) if not np.isnan(mt["pa"]) else "–")
        m4.metric("Commission error", fmt(1 - mt["ua"], 3) if not np.isnan(mt["ua"]) else "–")
    with b:
        kolom_imp = [c for c in ["Importance (MDI)", "Permutation importance (turun F1)"] if c in imp.columns]
        long = imp.melt(id_vars="Fitur", value_vars=kolom_imp, var_name="Metode", value_name="Nilai")
        fig = px.bar(long.sort_values("Nilai"), x="Nilai", y="Fitur", color="Metode", barmode="group",
                     orientation="h", title="Feature importance",
                     color_discrete_sequence=[HIJAU, ORANYE])
        st.plotly_chart(gaya(fig, 380), width="stretch")
    if perb is not None:
        st.markdown("##### Perbandingan algoritma (data uji)")
        st.dataframe(perb.round(3), width="stretch")
    st.caption(f"Parameter terbaik: {met['best_params']} · split: {met['split_mode']} · "
               f"sel kelapa = luas kelapa ≥ {met['min_frac']:.0%} luas sel. "
               "Kelas kelapa sangat minoritas, jadi utamakan Kappa, F1, PA, dan UA dibanding akurasi total.")

# ---------------- Tentang ----------------
with t5:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="card"><h4>Metode</h4>
Citra Sentinel-2 (B2, B3, B4, B8) dan DEM dirata-ratakan ke grid sel ±1 km. Fitur: NDVI, GNDVI, EVI, empat band, dan elevasi.
Model Random Forest dilatih untuk memisahkan sel kelapa (luas kelapa ≥ {met['min_frac']:.0%} luas sel) dari bukan kelapa,
dengan split data berbasis blok spasial.<br><br>
Estimasi luas = jumlah sel prediksi kelapa × rata-rata luas kelapa per sel kelapa ({met['mean_pos_ha']:.1f} ha).</div>""",
                    unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card"><h4>Keterbatasan</h4>
• Resolusi label ±1 km: satu sel mencampur kelapa dan tutupan lain.<br>
• Cakupan Sentinel-2 tidak lengkap; luas hanya untuk sel yang teramati.<br>
• Tanpa band SWIR sehingga NDMI tidak dipakai; satu periode waktu.<br>
• Data uji berasal dari wilayah yang sama dengan data latih.<br>
• Definisi luas BPS berbeda dengan hasil citra.</div>""", unsafe_allow_html=True)
