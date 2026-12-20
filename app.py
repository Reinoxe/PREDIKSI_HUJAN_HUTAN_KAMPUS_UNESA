# ============================================================
# WEB WRAPPER PREDIKSI HUJAN 30 MENIT KE DEPAN
# Visualisasi hasil data.py dan model.py
#
# Letakkan berkas ini sejajar dengan data.py dan model.py, sehingga
# folder "HASIL DATA" dan "HASIL MODEL" berada di folder yang sama.
# Jalankan: python -m streamlit run app.py
# ============================================================

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

# ----------------------- KONFIGURASI -------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "DATASET MURNI"
DATA_DIR = BASE_DIR / "HASIL DATA"
MODEL_DIR = BASE_DIR / "HASIL MODEL"
EXP_DIR = MODEL_DIR / "random_oversampling_tensorflow"

SCALER_FILE = DATA_DIR / "standard_scaler.pkl"
DATA_REPORT_FILE = DATA_DIR / "data_report.json"
FULL_DATA_FILE = DATA_DIR / "dataset_model_lengkap_raw.csv"
TEST_FILE = DATA_DIR / "test.csv"
SPLIT_RAW_FILES = {
    "Training": DATA_DIR / "train_raw.csv",
    "Validation": DATA_DIR / "validation_raw.csv",
    "Testing": DATA_DIR / "test_raw.csv",
}

KERAS_FILE = EXP_DIR / "model_tensorflow.keras"
EVAL_FILE = EXP_DIR / "hasil_evaluasi.json"
HISTORY_FILE = EXP_DIR / "training_history.csv"
REPORT_FILE = EXP_DIR / "classification_report.csv"
PRED_TEST_FILE = EXP_DIR / "prediksi_test.csv"
LATEST_FILE = MODEL_DIR / "prediksi_openmeteo_terbaru.csv"
LIVE_LOG_FILE = MODEL_DIR / "riwayat_prediksi_live.csv"

FEATURES = [
    "temperature_c", "dew_point_c", "humidity_pct",
    "wind_speed_kmh", "pressure_hpa", "wind_sin", "wind_cos",
]
FEATURE_LABELS = {
    "temperature_c": "Suhu (°C)",
    "dew_point_c": "Titik embun (°C)",
    "humidity_pct": "Kelembapan (%)",
    "wind_speed_kmh": "Kecepatan angin (km/jam)",
    "pressure_hpa": "Tekanan (hPa)",
    "wind_sin": "Arah angin (sin)",
    "wind_cos": "Arah angin (cos)",
}

INK = "#14283A"
RAIN = "#1F6FB5"
DRY = "#C98A1B"
MISS = "#B4452F"
GRID = "#D5E0E7"
MUTED = "#4A6072"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

st.set_page_config(page_title="Prediksi Hujan Hutan Kampus UNESA", page_icon="🌧️", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=Source+Sans+3:wght@400;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th { font-family: 'Source Sans 3', system-ui, sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'Bricolage Grotesque', 'Source Sans 3', sans-serif; letter-spacing: -0.01em; }
.block-container { max-width: 1180px; padding-top: 2.4rem; }
.hero { background: #FFFFFF; border: 1px solid #C9D6DE; border-radius: 8px; padding: 1.6rem 1.8rem 1.4rem; margin: 0.4rem 0 1rem; }
.hero p.hero-q { margin: 0; font-size: 1rem; color: #4A6072; }
.hero p.hero-a { margin: 0.1rem 0 2.6rem; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 3.2rem; line-height: 1.05; }
.hero p.hero-a.rain { color: #1F6FB5; }
.hero p.hero-a.dry { color: #C98A1B; }
.hero .gauge { position: relative; height: 14px; background: #E3EBF0; border-radius: 7px; margin: 0 0 0.45rem; }
.hero .gauge-fill { height: 100%; border-radius: 7px; }
.hero .gauge-fill.rain { background: #1F6FB5; }
.hero .gauge-fill.dry { background: #C98A1B; }
.hero .gauge-tick { position: absolute; top: -7px; width: 2px; height: 28px; background: #14283A; }
.hero .gauge-tick-label { position: absolute; top: -32px; transform: translateX(-50%); font-size: 0.85rem; color: #14283A; white-space: nowrap; }
.hero .gauge-scale { display: flex; justify-content: space-between; font-size: 0.85rem; color: #4A6072; }
.hero p.hero-meta { margin: 1rem 0 0; font-size: 0.9rem; color: #4A6072; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------- UTILITAS UMUM -----------------------

_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DF_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters


def show_chart(fig):
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None)


def show_table(df, hide_index=True):
    if _DF_HAS_WIDTH:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    else:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)


def style(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, system-ui, sans-serif", color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def empty(message):
    st.info(message)


def fmt_time(value):
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return "-"
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}, {ts:%H:%M}"


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _read_csv(path, mtime, **kwargs):
    return pd.read_csv(path, **kwargs)


def load_csv(path, **kwargs):
    """Baca CSV dengan cache; cache otomatis diperbarui saat berkas berubah."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return _read_csv(str(path), path.stat().st_mtime, **kwargs)
    except Exception as exc:
        st.warning(f"Gagal membaca {path.name}: {exc}")
        return None


def confusion_at(y, p, threshold):
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=precision,
                recall=recall, f1=f1, accuracy=accuracy)


def load_test_predictions():
    """Gabungkan prediksi test dengan kolom datetime dari test.csv (urutan baris sama)."""
    pred = load_csv(PRED_TEST_FILE)
    if pred is None:
        return None
    pred = pred.copy()
    test = load_csv(TEST_FILE, usecols=["datetime"])
    if test is not None and len(test) == len(pred):
        pred["datetime"] = pd.to_datetime(test["datetime"], errors="coerce").values
    return pred


# ----------------------- PREDIKSI LANGSUNG -------------------

@st.cache_resource(show_spinner=False)
def load_model_script(mtime):
    """Muat model.py sebagai modul agar fungsi fetch_openmeteo_latest dipakai ulang."""
    spec = importlib.util.spec_from_file_location("model_hujan_script", BASE_DIR / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource(show_spinner=False)
def load_keras(path, mtime):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def predict_live():
    for needed, hint in [
        (KERAS_FILE, "Jalankan model.py terlebih dahulu."),
        (EVAL_FILE, "Jalankan model.py terlebih dahulu."),
        (SCALER_FILE, "Jalankan data.py terlebih dahulu."),
        (BASE_DIR / "model.py", "model.py harus berada sejajar dengan app.py."),
    ]:
        if not needed.exists():
            raise FileNotFoundError(f"{needed.name} tidak ditemukan. {hint}")

    script = load_model_script((BASE_DIR / "model.py").stat().st_mtime)
    keras_model = load_keras(str(KERAS_FILE), KERAS_FILE.stat().st_mtime)
    threshold = float(load_json(EVAL_FILE)["threshold_validation"])

    raw, observation_time, fetched_time = script.fetch_openmeteo_latest()
    scaler = joblib.load(SCALER_FILE)
    scaled = scaler.transform(raw[FEATURES])
    probability = float(
        keras_model.predict(np.asarray(scaled, dtype=np.float32), verbose=0).ravel()[0]
    )
    horizon = int(script.PREDICTION_HORIZON_MINUTES)
    target_time = observation_time + timedelta(minutes=horizon)

    return {
        "observation_time_wib": observation_time.isoformat(),
        "fetch_time_wib": fetched_time.isoformat(timespec="seconds"),
        "target_time_wib": target_time.isoformat(),
        "rain_probability": probability,
        "prediction": "Hujan" if probability >= threshold else "Tidak hujan",
        "threshold": threshold,
        "horizon_minutes": horizon,
        **{c: float(raw[c].iloc[0]) for c in FEATURES},
    }


def append_live_log(result):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(
        LIVE_LOG_FILE, mode="a", header=not LIVE_LOG_FILE.exists(), index=False
    )


RECENT_HOURS = 48
OPEN_METEO_HOURLY = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,"
    "wind_speed_10m,wind_direction_10m"
)


def fetch_recent_context(result, hours=RECENT_HOURS):
    """Ambil data Open-Meteo per jam sebelum waktu observasi, lalu hitung
    probabilitas model pada setiap jam (hanya sebagai konteks, bukan masukan prediksi)."""
    script = load_model_script((BASE_DIR / "model.py").stat().st_mtime)
    keras_model = load_keras(str(KERAS_FILE), KERAS_FILE.stat().st_mtime)
    scaler = joblib.load(SCALER_FILE)

    params = {
        "latitude": script.LATITUDE,
        "longitude": script.LONGITUDE,
        "hourly": OPEN_METEO_HOURLY,
        "past_days": 3,
        "forecast_days": 1,
        "timezone": script.TIMEZONE,
    }
    response = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=30)
    response.raise_for_status()
    hourly = response.json()["hourly"]

    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        "temperature_c": hourly["temperature_2m"],
        "dew_point_c": hourly["dew_point_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
        "pressure_hpa": hourly["pressure_msl"],
        "wind_direction": hourly["wind_direction_10m"],
    })
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    radians = np.deg2rad(df["wind_direction"])
    df["wind_sin"] = np.sin(radians)
    df["wind_cos"] = np.cos(radians)

    obs = pd.Timestamp(result["observation_time_wib"]).tz_localize(None)
    df = df[(df["datetime"] >= obs - pd.Timedelta(hours=hours)) & (df["datetime"] <= obs)]
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    if df.empty:
        raise ValueError("Tidak ada data per jam sebelum waktu observasi.")

    scaled = scaler.transform(df[FEATURES])
    df["rain_probability"] = keras_model.predict(
        np.asarray(scaled, dtype=np.float32), verbose=0
    ).ravel()
    return df


def last_logged_inputs():
    """Masukan prediksi terakhir dari riwayat dashboard (dipakai bila belum ada prediksi di sesi ini)."""
    log = load_csv(LIVE_LOG_FILE)
    if log is None or log.empty:
        return None
    needed = FEATURES + ["observation_time_wib", "rain_probability", "threshold"]
    if any(c not in log.columns for c in needed):
        return None
    row = log.iloc[-1]
    if row[needed].isna().any():
        return None
    return row.to_dict()


def feature_status(value, series):
    """Persentil nilai terkini pada data latih dan status terhadap rentangnya."""
    lo, hi = float(series.min()), float(series.max())
    pct = float((series <= value).mean() * 100)
    if value < lo or value > hi:
        return pct, "Di luar rentang latih"
    if pct < 5 or pct > 95:
        return pct, "Tepi sebaran (<5% atau >95%)"
    return pct, "Dalam sebaran umum"


def render_live_context(current, recent):
    """Rincian data masukan prediksi terkini dan sebaran data terakhir."""
    train = load_csv(SPLIT_RAW_FILES["Training"], usecols=FEATURES)
    test = load_csv(SPLIT_RAW_FILES["Testing"], usecols=FEATURES)
    report = load_json(DATA_REPORT_FILE)
    scaler = joblib.load(SCALER_FILE) if SCALER_FILE.exists() else None
    obs_naive = pd.Timestamp(current["observation_time_wib"]).tz_localize(None)

    # --- Data yang dipakai untuk prediksi ---
    st.markdown("#### Data yang dipakai untuk prediksi ini")
    st.markdown(
        "Masukan model adalah **satu baris** berisi tujuh fitur dari kondisi *current* Open-Meteo "
        f"pada **{fmt_time(obs_naive)} WIB**. Titik embun dihitung dengan rumus Magnus, arah angin diubah "
        "menjadi sin/cos, lalu semua fitur dinormalisasi dengan StandardScaler yang dilatih pada data training. "
        "Model **tidak** memakai data jam-jam sebelumnya (tidak ada fitur lag); riwayat di bawah hanya konteks."
    )

    if report:
        names = [("Training", "train"), ("Validation", "validation"), ("Testing", "test")]
        counts = report.get("row_counts", {})
        ranges = report.get("date_ranges", {})
        rows = []
        for name, key in names:
            span = ranges.get(key, ["-", "-"])
            rows.append({
                "Bagian": name, "Sumber": "Weather Underground + IMERG",
                "Mulai": fmt_time(span[0]), "Selesai": fmt_time(span[1]),
                "Jumlah baris": f"{counts.get(key, 0):,}",
            })
        rows.append({
            "Bagian": "Prediksi terkini", "Sumber": "Open-Meteo (current)",
            "Mulai": fmt_time(obs_naive), "Selesai": fmt_time(obs_naive), "Jumlah baris": "1",
        })
        show_table(pd.DataFrame(rows))
        st.caption("Rentang waktu training, validation, dan testing berurutan (pembagian kronologis 70/15/15), "
                   "sehingga kondisi cuaca tiap bagian bisa berbeda. Data terkini berasal dari sumber lain "
                   "(model cuaca Open-Meteo, bukan stasiun Weather Underground), jadi pergeseran sebaran mungkin terjadi.")
    else:
        empty("data_report.json belum ada, sehingga rentang waktu data latih dan tes tidak dapat ditampilkan.")

    if train is not None:
        rows, outside = [], 0
        for i, c in enumerate(FEATURES):
            value = float(current[c])
            pct, status = feature_status(value, train[c])
            outside += status == "Di luar rentang latih"
            row = {
                "Fitur": FEATURE_LABELS[c],
                "Nilai terkini": round(value, 3),
                "Skala z": round((value - scaler.mean_[i]) / scaler.scale_[i], 2) if scaler is not None else None,
                "Rata-rata latih": round(float(train[c].mean()), 3),
                "Rentang latih": f"{train[c].min():.2f} sampai {train[c].max():.2f}",
                "Rentang tes": f"{test[c].min():.2f} sampai {test[c].max():.2f}" if test is not None else "-",
                "Persentil latih": f"{pct:.0f}%",
                "Status": status,
            }
            rows.append(row)
        show_table(pd.DataFrame(rows))
        if outside:
            st.warning(f"{outside} fitur berada di luar rentang data latih; prediksi ini perlu dibaca lebih hati-hati.")
    else:
        empty("train_raw.csv belum ada. Jalankan data.py untuk melihat posisi nilai terkini terhadap data latih.")

    # --- Sebaran data terakhir ---
    st.markdown("#### Sebaran data terakhir")
    feature = st.selectbox("Fitur", FEATURES, format_func=lambda c: FEATURE_LABELS[c], key="live_feature")
    value = float(current[feature])
    left, right = st.columns(2)

    with left:
        st.markdown(f"**{FEATURE_LABELS[feature]} per jam, {RECENT_HOURS} jam sebelum observasi**")
        if recent is None or recent.empty:
            empty("Data jam-jam sebelumnya belum dimuat. Klik \"Ambil prediksi sekarang\".")
        else:
            fig = go.Figure()
            if train is not None:
                lo, hi = train[feature].quantile([0.05, 0.95])
                fig.add_hrect(y0=float(lo), y1=float(hi), fillcolor=GRID, opacity=0.5, line_width=0,
                              annotation_text="persentil 5 sampai 95 data latih",
                              annotation_position="top left")
            fig.add_trace(go.Scatter(x=recent["datetime"], y=recent[feature], name="Per jam",
                                     mode="lines+markers", line=dict(color=RAIN, width=2),
                                     marker=dict(size=4)))
            fig.add_trace(go.Scatter(x=[obs_naive], y=[value], name="Terkini", mode="markers",
                                     marker=dict(color=INK, size=11, symbol="diamond")))
            fig.update_yaxes(title=FEATURE_LABELS[feature])
            show_chart(style(fig, 320))

    with right:
        st.markdown(f"**Posisi nilai terkini pada sebaran data latih dan tes**")
        if train is None and test is None:
            empty("train_raw.csv dan test_raw.csv belum ada.")
        else:
            fig = go.Figure()
            for label, data, color in [("Data latih", train, DRY), ("Data tes", test, RAIN)]:
                if data is not None:
                    fig.add_trace(go.Histogram(x=data[feature], name=label, nbinsx=40,
                                               histnorm="probability density", opacity=0.55,
                                               marker_color=color))
            fig.update_layout(barmode="overlay")
            fig.add_vline(x=value, line_dash="dash", line_color=INK,
                          annotation_text=f"terkini {value:.2f}", annotation_position="top")
            fig.update_xaxes(title=FEATURE_LABELS[feature])
            fig.update_yaxes(title="Kepadatan")
            show_chart(style(fig, 320))

    # --- Sebaran antar dua variabel (seluruh data) ---
    st.markdown("#### Hubungan dua variabel (seluruh data)")
    full = load_csv(FULL_DATA_FILE, usecols=FEATURES + ["rain"])
    if full is None or full.empty:
        empty("dataset_model_lengkap_raw.csv belum ada. Jalankan data.py terlebih dahulu.")
    else:
        sx, sy = st.columns(2)
        x_var = sx.selectbox("Variabel X", FEATURES, index=0,
                             format_func=lambda c: FEATURE_LABELS[c], key="live_scatter_x")
        y_var = sy.selectbox("Variabel Y", FEATURES, index=2,
                             format_func=lambda c: FEATURE_LABELS[c], key="live_scatter_y")
        plot_df = full
        if len(plot_df) > 8000:
            plot_df = plot_df.sample(8000, random_state=42)
        fig = go.Figure()
        for label, cls, color in [("Tidak hujan", 0, DRY), ("Hujan", 1, RAIN)]:
            part = plot_df[plot_df["rain"] == cls]
            fig.add_trace(go.Scattergl(
                x=part[x_var], y=part[y_var], name=label, mode="markers",
                marker=dict(color=color, size=4, opacity=0.35),
            ))
        if recent is not None and not recent.empty:
            fig.add_trace(go.Scatter(
                x=recent[x_var], y=recent[y_var], name="Per jam (48 jam terakhir)", mode="lines+markers",
                line=dict(color=MUTED, width=1), marker=dict(size=5, color=MUTED),
            ))
        fig.add_trace(go.Scatter(
            x=[float(current[x_var])], y=[float(current[y_var])], name="Terkini", mode="markers",
            marker=dict(color=INK, size=14, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
        ))
        fig.update_xaxes(title=FEATURE_LABELS[x_var])
        fig.update_yaxes(title=FEATURE_LABELS[y_var])
        show_chart(style(fig, 420))
        st.caption(f"Setiap titik adalah satu interval 30 menit dari seluruh data model (latih, validasi, dan tes), "
                   f"diberi warna menurut label hujan IMERG. Ditampilkan sampel acak hingga 8.000 titik dari {len(full):,} baris. "
                   "Untuk variabel arah angin (sin/cos), titik membentuk lingkaran karena keduanya berasal dari satu sudut.")

    if recent is not None and not recent.empty:
        st.markdown("#### Probabilitas model pada jam-jam sebelumnya")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recent["datetime"], y=recent["rain_probability"],
                                 name="Probabilitas per jam", mode="lines+markers",
                                 line=dict(color=RAIN, width=2), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=[obs_naive], y=[float(current["rain_probability"])],
                                 name="Prediksi terkini", mode="markers",
                                 marker=dict(color=INK, size=11, symbol="diamond")))
        fig.add_hline(y=float(current["threshold"]), line_dash="dash", line_color=INK,
                      annotation_text=f"ambang {float(current['threshold']):.2f}",
                      annotation_position="bottom right")
        fig.update_yaxes(range=[0, 1], title="Probabilitas")
        show_chart(style(fig, 280))
        st.caption("Model dijalankan ulang pada data per jam Open-Meteo yang sama untuk memberi gambaran perilakunya. "
                   "Ini bukan observasi stasiun dan bukan ukuran akurasi.")

        with st.expander("Data per jam yang ditampilkan"):
            table = recent.sort_values("datetime", ascending=False)
            view = pd.DataFrame({"Waktu (WIB)": table["datetime"].dt.strftime("%d-%m-%Y %H:%M")})
            for c in FEATURES:
                view[FEATURE_LABELS[c]] = table[c].round(3).values
            view["Probabilitas hujan"] = table["rain_probability"].round(4).values
            show_table(view)


def render_hero(probability, threshold, observation, target):
    is_rain = probability >= threshold
    state = "Hujan" if is_rain else "Tidak hujan"
    cls = "rain" if is_rain else "dry"
    prob_pct = max(0.0, min(probability * 100, 100.0))
    thr_pct = max(0.0, min(threshold * 100, 100.0))
    label_pct = min(max(thr_pct, 7.0), 93.0)
    html = (
        '<div class="hero">'
        '<p class="hero-q">Hujan di Hutan Kampus UNESA dalam 30 menit?</p>'
        f'<p class="hero-a {cls}">{state}</p>'
        '<div class="gauge">'
        f'<div class="gauge-fill {cls}" style="width:{prob_pct:.1f}%"></div>'
        f'<div class="gauge-tick" style="left:{thr_pct:.1f}%"></div>'
        f'<div class="gauge-tick-label" style="left:{label_pct:.1f}%">ambang {thr_pct:.0f}%</div>'
        '</div>'
        '<div class="gauge-scale"><span>0%</span>'
        f'<span>probabilitas hujan {prob_pct:.1f}%</span><span>100%</span></div>'
        f'<p class="hero-meta">Observasi {fmt_time(observation)} WIB, berlaku hingga {fmt_time(target)} WIB</p>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ----------------------- TAB 1: PREDIKSI TERKINI -------------

def tab_live():
    hero = st.container()
    clicked = st.button("Ambil prediksi sekarang", type="primary")

    if clicked:
        with st.spinner("Mengambil data Open-Meteo dan menjalankan model..."):
            try:
                result = predict_live()
            except Exception as exc:
                st.error(f"Prediksi gagal: {exc}")
            else:
                st.session_state["live"] = result
                append_live_log(result)
                try:
                    st.session_state["recent"] = fetch_recent_context(result)
                except Exception as exc:
                    st.session_state["recent"] = None
                    st.warning(f"Data jam-jam sebelumnya gagal diambil: {exc}")

    live = st.session_state.get("live")
    latest = load_csv(LATEST_FILE)

    with hero:
        if live:
            render_hero(live["rain_probability"], live["threshold"],
                        live["observation_time_wib"], live["target_time_wib"])
            st.caption(f"Diambil dari Open-Meteo pada {fmt_time(live['fetch_time_wib'])} WIB.")
        elif latest is not None and len(latest):
            row = latest.iloc[-1]
            render_hero(float(row["rain_probability"]), float(row["threshold"]),
                        row["observation_time_wib"], row["target_time_wib"])
            st.caption(f"Hasil terakhir yang disimpan model.py, diambil {fmt_time(row['fetch_time_wib'])} WIB.")
        else:
            empty("Belum ada prediksi. Klik tombol di bawah, atau jalankan model.py di tab Jalankan program.")

    if live:
        render_live_context(live, st.session_state.get("recent"))
    else:
        logged = last_logged_inputs()
        if logged:
            st.caption("Menampilkan masukan dari prediksi terakhir pada riwayat dashboard. "
                       "Klik \"Ambil prediksi sekarang\" untuk memuat data terbaru dan jam-jam sebelumnya.")
            render_live_context(logged, None)

    history = load_csv(LIVE_LOG_FILE)
    if history is not None and len(history):
        st.markdown("#### Riwayat prediksi dari dashboard")
        history = history.copy()
        history["waktu"] = (
            pd.to_datetime(history["fetch_time_wib"], errors="coerce", utc=True)
            .dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
        )
        history = history.sort_values("waktu")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=history["waktu"], y=history["rain_probability"],
            mode="lines+markers", name="Probabilitas hujan",
            line=dict(color=RAIN, width=2), marker=dict(size=7),
        ))
        fig.add_trace(go.Scatter(
            x=history["waktu"], y=history["threshold"],
            mode="lines", name="Ambang batas",
            line=dict(color=INK, width=1.5, dash="dash"),
        ))
        fig.update_yaxes(range=[0, 1], title="Probabilitas")
        show_chart(style(fig, 280))
        table = history.sort_values("waktu", ascending=False).head(15)
        show_table(pd.DataFrame({
            "Diambil (WIB)": table["waktu"].dt.strftime("%d-%m-%Y %H:%M"),
            "Probabilitas": table["rain_probability"].round(4),
            "Ambang": table["threshold"].round(2),
            "Prediksi": table["prediction"],
        }))


# ----------------------- TAB 2: DATA -------------------------

def tab_data():
    report = load_json(DATA_REPORT_FILE)
    if report is None:
        empty("Laporan data belum ada. Jalankan data.py di tab Jalankan program.")
        return

    counts = report.get("row_counts", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ambang label hujan", f"> {report.get('rain_threshold_mm', 0)} mm")
    c2.metric("Jumlah fitur", len(report.get("features", [])))
    c3.metric("Data model lengkap", f"{counts.get('model_complete', 0):,}")
    c4.metric("Label hilang setelah join", f"{report.get('missing_target_after_join', 0):,}")
    st.caption(f"{report.get('split', '')}. {report.get('scaler', '')}.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Jumlah baris di tiap tahap")
        stages = [("Weather Underground", "wu"), ("IMERG", "imerg"),
                  ("Hasil join", "joined"), ("Data model lengkap", "model_complete")]
        values = [counts.get(key, 0) for _, key in stages]
        fig = go.Figure(go.Bar(
            y=[name for name, _ in stages], x=values, orientation="h",
            marker_color=RAIN, text=[f"{v:,}" for v in values],
            textposition="outside", cliponaxis=False,
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, max(values + [1]) * 1.18])
        show_chart(style(fig, 280))

    dist = report.get("class_distribution", {})
    ranges = report.get("date_ranges", {})
    names = {"train": "Training", "validation": "Validation", "test": "Testing"}
    rows = []
    for key, name in names.items():
        no_rain = int(dist.get(key, {}).get("0", 0))
        rain = int(dist.get(key, {}).get("1", 0))
        total = no_rain + rain
        span = ranges.get(key, ["-", "-"])
        rows.append({
            "Bagian": name, "Tidak hujan": no_rain, "Hujan": rain,
            "Persentase hujan": round(rain / total * 100, 1) if total else 0.0,
            "Mulai": str(span[0])[:16], "Selesai": str(span[1])[:16],
        })
    split_df = pd.DataFrame(rows)

    with right:
        st.markdown("#### Distribusi kelas per bagian")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=split_df["Bagian"], x=split_df["Tidak hujan"], name="Tidak hujan",
                             orientation="h", marker_color=DRY))
        fig.add_trace(go.Bar(y=split_df["Bagian"], x=split_df["Hujan"], name="Hujan",
                             orientation="h", marker_color=RAIN))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(autorange="reversed")
        show_chart(style(fig, 280))
    show_table(split_df)

    with st.expander("Status IMERG dan nilai kosong setelah join"):
        a, b = st.columns(2)
        status = report.get("imerg_status_counts", {})
        if status:
            fig = go.Figure(go.Bar(x=list(status.keys()), y=list(status.values()), marker_color=RAIN))
            fig.update_yaxes(title="Jumlah baris")
            a.markdown("**Status IMERG**")
            with a:
                show_chart(style(fig, 260))
        missing = report.get("missing_features_in_join", {})
        b.markdown("**Nilai kosong per fitur setelah join**")
        with b:
            show_table(pd.DataFrame({
                "Fitur": [FEATURE_LABELS.get(k, k) for k in missing],
                "Kosong": list(missing.values()),
            }))

    st.markdown("#### Proporsi hujan per bulan")
    full = load_csv(FULL_DATA_FILE, usecols=["datetime", "rain"], parse_dates=["datetime"])
    if full is None:
        empty("dataset_model_lengkap_raw.csv belum ada.")
    else:
        monthly = full.groupby(full["datetime"].dt.to_period("M"))["rain"].agg(["mean", "size"]).reset_index()
        monthly["bulan"] = monthly["datetime"].astype(str)
        fig = go.Figure(go.Bar(
            x=monthly["bulan"], y=monthly["mean"] * 100, marker_color=RAIN,
            customdata=monthly["size"],
            hovertemplate="%{x}<br>%{y:.1f}% berlabel hujan dari %{customdata:,} baris<extra></extra>",
        ))
        fig.update_yaxes(title="Berlabel hujan (%)")
        show_chart(style(fig, 280))

    st.markdown("#### Sebaran fitur menurut kelas")
    s1, s2 = st.columns([1, 2])
    split_name = s1.selectbox("Bagian data", list(SPLIT_RAW_FILES))
    feature = s2.selectbox("Fitur", FEATURES, format_func=lambda c: FEATURE_LABELS[c])
    raw = load_csv(SPLIT_RAW_FILES[split_name], usecols=FEATURES + ["rain"])
    if raw is None:
        empty(f"{SPLIT_RAW_FILES[split_name].name} belum ada.")
        return
    fig = go.Figure()
    for label, value, color in [("Tidak hujan", 0, DRY), ("Hujan", 1, RAIN)]:
        fig.add_trace(go.Histogram(
            x=raw.loc[raw["rain"] == value, feature], name=label, nbinsx=40,
            histnorm="probability density", opacity=0.6, marker_color=color,
        ))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=FEATURE_LABELS[feature])
    fig.update_yaxes(title="Kepadatan")
    show_chart(style(fig, 300))

    with st.expander("Korelasi antarfitur"):
        corr = raw[FEATURES + ["rain"]].corr()
        labels = [FEATURE_LABELS.get(c, "Hujan") for c in corr.columns]
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
            colorscale=[[0, MISS], [0.5, "#F2F6F8"], [1, RAIN]],
            text=np.round(corr.values, 2), texttemplate="%{text}",
        ))
        fig.update_yaxes(autorange="reversed")
        show_chart(style(fig, 460))


# ----------------------- TAB 3: MODEL ------------------------

CURVES = {
    "Loss": ("loss", "val_loss"),
    "Akurasi": ("accuracy", "val_accuracy"),
    "Presisi": ("precision", "val_precision"),
    "Recall": ("recall", "val_recall"),
    "AUC": ("auc", "val_auc"),
}


def confusion_figure(tn, fp, fn, tp):
    z = np.array([[tn, fp], [fn, tp]], dtype=float)
    totals = z.sum(axis=1, keepdims=True)
    share = np.divide(z, totals, out=np.zeros_like(z), where=totals > 0)
    text = [[f"{int(z[i, j]):,}<br>{share[i, j] * 100:.1f}%" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=share, x=["Prediksi tidak hujan", "Prediksi hujan"],
        y=["Aktual tidak hujan", "Aktual hujan"], text=text, texttemplate="%{text}",
        colorscale=[[0, "#F2F6F8"], [1, RAIN]], zmin=0, zmax=1,
        showscale=False, hoverinfo="skip",
    ))
    fig.update_yaxes(autorange="reversed")
    return style(fig, 320)


def tab_model():
    metrics = load_json(EVAL_FILE)
    if metrics is None:
        empty("Hasil evaluasi belum ada. Jalankan model.py di tab Jalankan program.")
        return

    items = [("Akurasi", "accuracy"), ("Presisi", "precision"), ("Recall", "recall"),
             ("F1", "f1_score"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]
    for col, (label, key) in zip(st.columns(len(items)), items):
        value = metrics.get(key)
        col.metric(label, "-" if value is None else f"{value:.3f}")
    threshold = float(metrics.get("threshold_validation", 0.5))
    st.caption(
        f"Semua angka dihitung pada data test dengan ambang batas {threshold:.2f}, "
        f"yaitu ambang yang memberi F1 tertinggi pada data validation "
        f"(F1 validation {metrics.get('validation_f1_at_selected_threshold', 0):.3f})."
    )

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Matriks konfusi (data test)")
        show_chart(confusion_figure(metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]))
        st.caption("Persentase dihitung per baris, sehingga sel kanan bawah adalah recall dan sel kiri atas adalah spesifisitas.")
    with right:
        st.markdown("#### Laporan klasifikasi")
        report = load_csv(REPORT_FILE, index_col=0)
        if report is not None:
            report = report.round(4).reset_index().rename(columns={"index": "Kelas"})
            show_table(report)
        else:
            empty("classification_report.csv belum ada.")

    st.markdown("#### Kurva pelatihan")
    history = load_csv(HISTORY_FILE)
    if history is None:
        empty("training_history.csv belum ada.")
    else:
        choice = st.radio("Metrik", list(CURVES), horizontal=True)
        train_key, val_key = CURVES[choice]
        epochs = np.arange(1, len(history) + 1)
        fig = go.Figure()
        if train_key in history:
            fig.add_trace(go.Scatter(x=epochs, y=history[train_key], name="Training",
                                     line=dict(color=DRY, width=2)))
        if val_key in history:
            fig.add_trace(go.Scatter(x=epochs, y=history[val_key], name="Validation",
                                     line=dict(color=RAIN, width=2)))
        if "val_loss" in history:
            best = int(history["val_loss"].idxmin()) + 1
            fig.add_vline(x=best, line_dash="dot", line_color=INK,
                          annotation_text=f"epoch {best}: val_loss terendah", annotation_position="top")
        fig.update_xaxes(title="Epoch")
        show_chart(style(fig, 320))
        st.caption("Bobot model dipulihkan ke epoch dengan val_loss terendah. Training dihitung pada data hasil oversampling "
                   "yang seimbang, sedangkan validation tetap pada proporsi asli, sehingga akurasi dan presisi keduanya tidak setara.")

    pred = load_csv(PRED_TEST_FILE)
    if pred is None:
        empty("prediksi_test.csv belum ada.")
        return
    y = pred["y_actual"].to_numpy()
    p = pred["probability_rain"].to_numpy()
    if len(np.unique(y)) < 2:
        empty("Data test hanya memuat satu kelas, kurva ROC dan PR tidak dapat dibuat.")
        return

    tn, fp, fn, tp = (metrics[k] for k in ("tn", "fp", "fn", "tp"))
    op_tpr = tp / (tp + fn) if tp + fn else 0.0
    op_fpr = fp / (fp + tn) if fp + tn else 0.0
    op_prec = tp / (tp + fp) if tp + fp else 0.0

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("#### Kurva ROC")
        fpr, tpr, _ = roc_curve(y, p)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC-AUC {metrics.get('roc_auc') or 0:.3f}",
                                 line=dict(color=RAIN, width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Acak", line=dict(color=GRID, dash="dash")))
        fig.add_trace(go.Scatter(x=[op_fpr], y=[op_tpr], name="Ambang terpilih", mode="markers",
                                 marker=dict(color=INK, size=10)))
        fig.update_xaxes(title="False positive rate", range=[0, 1])
        fig.update_yaxes(title="True positive rate", range=[0, 1.02])
        show_chart(style(fig, 340))
    with r2:
        st.markdown("#### Kurva presisi-recall")
        prec, rec, _ = precision_recall_curve(y, p)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, name=f"PR-AUC {metrics.get('pr_auc') or 0:.3f}",
                                 line=dict(color=RAIN, width=2)))
        fig.add_hline(y=float(y.mean()), line_dash="dash", line_color=MUTED,
                      annotation_text="proporsi hujan di data test", annotation_position="bottom right")
        fig.add_trace(go.Scatter(x=[op_tpr], y=[op_prec], name="Ambang terpilih", mode="markers",
                                 marker=dict(color=INK, size=10)))
        fig.update_xaxes(title="Recall", range=[0, 1])
        fig.update_yaxes(title="Presisi", range=[0, 1.02])
        show_chart(style(fig, 340))

    st.markdown("#### Sebaran probabilitas menurut kelas aktual")
    fig = go.Figure()
    for label, value, color in [("Aktual tidak hujan", 0, DRY), ("Aktual hujan", 1, RAIN)]:
        fig.add_trace(go.Histogram(
            x=p[y == value], name=label, histnorm="percent", opacity=0.6, marker_color=color,
            xbins=dict(start=0, end=1, size=0.02),
        ))
    fig.update_layout(barmode="overlay")
    fig.add_vline(x=threshold, line_dash="dash", line_color=INK,
                  annotation_text=f"ambang {threshold:.2f}", annotation_position="top")
    fig.update_xaxes(title="Probabilitas hujan", range=[0, 1])
    fig.update_yaxes(title="Persen dalam kelas")
    show_chart(style(fig, 300))


# ----------------------- TAB 4: PENGUJIAN --------------------

def tab_test():
    metrics = load_json(EVAL_FILE)
    pred = load_test_predictions()
    if metrics is None or pred is None:
        empty("Prediksi test belum ada. Jalankan model.py di tab Jalankan program.")
        return
    official = float(metrics.get("threshold_validation", 0.5))
    y = pred["y_actual"].to_numpy()
    p = pred["probability_rain"].to_numpy()

    st.markdown("#### Linimasa prediksi pada data test")
    if "datetime" not in pred or pred["datetime"].isna().all():
        empty("Kolom waktu tidak dapat dipasangkan (jumlah baris test.csv berbeda dengan prediksi_test.csv).")
    else:
        pred = pred.dropna(subset=["datetime"])
        dates = pred["datetime"].dt.date
        dmin, dmax = dates.min(), dates.max()
        if dmin < dmax:
            start_default = max(dmin, dmax - timedelta(days=13))
            d0, d1 = st.slider("Rentang tanggal", min_value=dmin, max_value=dmax,
                               value=(start_default, dmax))
        else:
            d0, d1 = dmin, dmax
        win = pred[(dates >= d0) & (dates <= d1)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=win["datetime"], y=win["probability_rain"], name="Probabilitas hujan",
                                 mode="lines", line=dict(color=RAIN, width=1.5)))
        hit = win[win["y_actual"] == 1]
        fig.add_trace(go.Scatter(x=hit["datetime"], y=np.full(len(hit), 1.06), name="Hujan aktual",
                                 mode="markers", marker=dict(color=RAIN, symbol="line-ns-open", size=9,
                                                             line=dict(width=2, color=RAIN))))
        said = win[win["prediction"] == 1]
        fig.add_trace(go.Scatter(x=said["datetime"], y=np.full(len(said), 1.12), name="Prediksi hujan",
                                 mode="markers", marker=dict(color=DRY, symbol="line-ns-open", size=9,
                                                             line=dict(width=2, color=DRY))))
        fig.add_hline(y=official, line_dash="dash", line_color=INK,
                      annotation_text=f"ambang {official:.2f}", annotation_position="bottom right")
        fig.update_yaxes(range=[-0.03, 1.18], tickvals=[0, 0.25, 0.5, 0.75, 1], title="Probabilitas")
        show_chart(style(fig, 360))

        daily = win.groupby(win["datetime"].dt.date).agg(
            aktual=("y_actual", "sum"), prediksi=("prediction", "sum"))
        st.markdown("#### Jumlah interval berhujan per hari")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=daily.index, y=daily["aktual"], name="Aktual", marker_color=RAIN))
        fig.add_trace(go.Bar(x=daily.index, y=daily["prediksi"], name="Prediksi", marker_color=DRY))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Interval 30 menit")
        show_chart(style(fig, 280))

    st.markdown("#### Eksplorasi ambang batas")
    st.caption("Menggeser ambang di sini hanya untuk melihat pertukaran antara presisi dan recall. "
               "Untuk laporan, pakai ambang resmi yang dipilih dari data validation; memilih ambang pada data test "
               "membuat hasil menjadi terlalu optimistis.")
    chosen = st.slider("Ambang batas", 0.05, 0.95, float(round(official, 2)), 0.01)
    now = confusion_at(y, p, chosen)
    base = confusion_at(y, p, official)
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [("Akurasi", "accuracy"), ("Presisi", "precision"),
                                         ("Recall", "recall"), ("F1", "f1")]):
        col.metric(label, f"{now[key]:.3f}", delta=f"{now[key] - base[key]:+.3f}")
    st.caption(f"TN {now['tn']:,}, FP {now['fp']:,}, FN {now['fn']:,}, TP {now['tp']:,}. "
               f"Selisih dibandingkan ambang resmi {official:.2f}.")

    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = pd.DataFrame([{"t": t, **confusion_at(y, p, t)} for t in grid])
    fig = go.Figure()
    for label, key, color in [("Presisi", "precision", DRY), ("Recall", "recall", RAIN), ("F1", "f1", INK)]:
        fig.add_trace(go.Scatter(x=sweep["t"], y=sweep[key], name=label, line=dict(color=color, width=2)))
    fig.add_vline(x=chosen, line_dash="dot", line_color=MUTED)
    fig.add_vline(x=official, line_dash="dash", line_color=INK,
                  annotation_text="ambang resmi", annotation_position="top")
    fig.update_xaxes(title="Ambang batas")
    fig.update_yaxes(range=[0, 1.02])
    show_chart(style(fig, 320))


# ----------------------- TAB 5: JALANKAN PROGRAM -------------

def run_script(name, log_lines, log_box):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    process = subprocess.Popen(
        [sys.executable, "-u", str(BASE_DIR / name)],
        cwd=BASE_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    for line in process.stdout:
        log_lines.append(line.rstrip())
        log_box.code("\n".join(log_lines[-200:]), language="text")
    return process.wait()


def file_status():
    entries = [
        ("Masukan", DATASET_DIR / "Data_Meteorologi.xlsx"),
        ("Masukan", DATASET_DIR / "Data_IMERG.xlsx"),
        ("Masukan", DATASET_DIR / "openmeteo_realtime.xlsx"),
        ("data.py", DATA_DIR / "train.csv"),
        ("data.py", DATA_DIR / "validation.csv"),
        ("data.py", DATA_DIR / "test.csv"),
        ("data.py", SCALER_FILE),
        ("data.py", DATA_REPORT_FILE),
        ("model.py", KERAS_FILE),
        ("model.py", EVAL_FILE),
        ("model.py", PRED_TEST_FILE),
        ("model.py", LATEST_FILE),
    ]
    rows = []
    for group, path in entries:
        exists = path.exists()
        rows.append({
            "Asal": group, "Berkas": path.name,
            "Status": "Ada" if exists else "Belum ada",
            "Terakhir diubah": fmt_time(datetime.fromtimestamp(path.stat().st_mtime)) if exists else "-",
        })
    return pd.DataFrame(rows)


def tab_run():
    st.markdown("Jalankan program langsung dari sini. Urutan yang benar adalah data.py lebih dulu, lalu model.py.")
    c1, c2, c3 = st.columns(3)
    run_data = c1.button("Jalankan data.py")
    run_model = c2.button("Jalankan model.py")
    run_both = c3.button("Jalankan keduanya")

    jobs = []
    if run_data:
        jobs = ["data.py"]
    elif run_model:
        jobs = ["model.py"]
    elif run_both:
        jobs = ["data.py", "model.py"]

    if jobs:
        missing = [j for j in jobs if not (BASE_DIR / j).exists()]
        if missing:
            st.error(f"Berkas tidak ditemukan di {BASE_DIR}: {', '.join(missing)}")
        else:
            log_lines, ok = [], True
            log_box = st.empty()
            with st.spinner(f"Menjalankan {' lalu '.join(jobs)}... Pelatihan model dapat memakan waktu beberapa menit."):
                for job in jobs:
                    log_lines.append(f"$ python {job}")
                    if run_script(job, log_lines, log_box) != 0:
                        ok = False
                        break
            st.session_state["run_result"] = {
                "ok": ok, "jobs": jobs, "log": "\n".join(log_lines), "time": datetime.now(),
            }
            st.session_state.pop("live", None)
            st.rerun()

    result = st.session_state.get("run_result")
    if result:
        label = " lalu ".join(result["jobs"])
        if result["ok"]:
            st.success(f"{label} selesai pada {fmt_time(result['time'])}. Tab lain sudah memuat hasil terbaru.")
        else:
            st.error(f"{label} berhenti karena galat. Baca log di bawah untuk penyebabnya.")
        st.code(result["log"][-20000:], language="text")

    st.markdown("#### Status berkas")
    show_table(file_status())


# ----------------------- HALAMAN UTAMA -----------------------

def main():
    st.title("PREDIKSI HUJAN HUTAN KAMPUS UNESA")
    st.caption("Hutan Kampus UNESA. Data latih dari Weather Underground dan NASA IMERG, "
               "masukan terkini dari Open-Meteo, model MLP TensorFlow.")

    tabs = st.tabs(["Prediksi terkini", "Data", "Model", "Pengujian", "Jalankan program"])
    for tab, render in zip(tabs, [tab_live, tab_data, tab_model, tab_test, tab_run]):
        with tab:
            render()


main()
