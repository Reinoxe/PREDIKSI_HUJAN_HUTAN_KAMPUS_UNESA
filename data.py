# ============================================================
# PREPROCESSING DATA PREDIKSI HUJAN 30 MENIT KE DEPAN - JUANDA
# Dataset yang digunakan:
#   DATASET MURNI/Data_Meteorologi.xlsx
#   DATASET MURNI/Data_IMERG.xlsx
#   DATASET MURNI/openmeteo_realtime.xlsx
#
# Output disimpan ke folder HASIL DATA.
# Label: rain = 1 jika curah hujan 30 menit > 0 mm; selain itu 0.
# Timestamp WU dan IMERG menggunakan datetime WIB.
# ============================================================

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "DATASET MURNI"
OUTPUT_DIR = BASE_DIR / "HASIL DATA"

WU_FILE = DATASET_DIR / "Data_Meteorologi.xlsx"
IMERG_FILE = DATASET_DIR / "Data_IMERG.xlsx"
OPEN_METEO_FILE = DATASET_DIR / "openmeteo_realtime.xlsx"

TIMEZONE = "Asia/Jakarta"
RAIN_THRESHOLD_MM = 0.0
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

FEATURE_COLUMNS = [
    "temperature_c", "dew_point_c", "humidity_pct",
    "wind_speed_kmh", "pressure_hpa", "wind_sin", "wind_cos"
]


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}\n"
            "Pastikan nama file dan folder sesuai dengan struktur proyek."
        )


def parse_number(series):
    """Mengubah teks bersatuan seperti '25 °C', '94 %', '1,007.64 hPa' menjadi angka."""
    s = series.astype(str).str.replace("\u00a0", " ", regex=False).str.strip()
    s = s.str.replace(",", "", regex=False)
    s = s.str.replace(r"[^0-9.\-+]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def compass_to_degrees(series):
    mapping = {
        "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5,
        "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
        "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
        "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5,
    }
    text = series.astype(str).str.strip().str.upper()
    numeric = pd.to_numeric(text, errors="coerce")
    mapped = text.map(mapping)
    return numeric.fillna(mapped)


def load_wu():
    print("Membaca Weather Underground...")
    check_file(WU_FILE)
    raw = pd.read_excel(WU_FILE)

    required = ["Date", "Temperature", "Dew_Point", "Humidity", "Wind_Speed", "Pressure"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Kolom WU tidak ditemukan: {missing}. Kolom tersedia: {list(raw.columns)}")

    df = pd.DataFrame()
    df["datetime"] = pd.to_datetime(raw["Date"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["temperature_c"] = parse_number(raw["Temperature"])
    df["dew_point_c"] = parse_number(raw["Dew_Point"])
    df["humidity_pct"] = parse_number(raw["Humidity"])
    df["wind_speed_kmh"] = parse_number(raw["Wind_Speed"])
    df["pressure_hpa"] = parse_number(raw["Pressure"])

    # Dataset WU yang diunggah memiliki kolom Wind berisi arah kompas
    # (contoh VAR, W, WSW), bukan kolom arah numerik.
    if "Wind" in raw.columns:
        direction = compass_to_degrees(raw["Wind"])
        radians = np.deg2rad(direction)
        df["wind_sin"] = np.sin(radians)
        df["wind_cos"] = np.cos(radians)
        calm = raw["Wind"].astype(str).str.strip().str.upper().isin(["VAR", "CALM", "VARIABLE"])
        df.loc[calm, ["wind_sin", "wind_cos"]] = 0.0
    else:
        raise ValueError("Kolom 'Wind' tidak ditemukan pada dataset WU.")

    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    duplicate_count = int(df["datetime"].duplicated().sum())
    df = df.drop_duplicates("datetime", keep="first").reset_index(drop=True)

    # Pemeriksaan rentang fisik; nilai angin 0 tetap valid.
    df.loc[~df["humidity_pct"].between(0, 100), "humidity_pct"] = np.nan
    df.loc[df["wind_speed_kmh"] < 0, "wind_speed_kmh"] = np.nan
    df.loc[df["pressure_hpa"] <= 0, "pressure_hpa"] = np.nan
    print(f"  WU: {len(df):,} baris; duplikat dihapus: {duplicate_count:,}")
    print("  Missing fitur WU:")
    print(df[FEATURE_COLUMNS].isna().sum().to_string())
    return df


def load_imerg():
    print("\nMembaca NASA IMERG...")
    check_file(IMERG_FILE)
    raw = pd.read_excel(IMERG_FILE)

    required = ["datetime_wib", "precipitation_mm_30min_est", "status"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Kolom IMERG tidak ditemukan: {missing}. Kolom tersedia: {list(raw.columns)}")

    df = pd.DataFrame()
    df["datetime"] = pd.to_datetime(raw["datetime_wib"], errors="coerce")
    df["precipitation_mm_30min_est"] = pd.to_numeric(
        raw["precipitation_mm_30min_est"], errors="coerce"
    )
    df["imerg_status"] = raw["status"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    duplicate_count = int(df["datetime"].duplicated().sum())
    df = df.drop_duplicates("datetime", keep="first").reset_index(drop=True)
    df.loc[df["precipitation_mm_30min_est"] < 0, "precipitation_mm_30min_est"] = np.nan

    # Tidak ada pengisian nol untuk label yang hilang.
    # Hanya nilai curah hujan yang benar-benar tersedia yang diberi label.
    df["rain"] = np.nan
    valid = df["precipitation_mm_30min_est"].notna()
    df.loc[valid, "rain"] = (
        df.loc[valid, "precipitation_mm_30min_est"] > RAIN_THRESHOLD_MM
    ).astype(int)

    print(f"  IMERG: {len(df):,} baris; duplikat dihapus: {duplicate_count:,}")
    print("  Status IMERG:")
    print(df["imerg_status"].value_counts(dropna=False).to_string())
    print("  Distribusi label:")
    print(df["rain"].value_counts(dropna=False).to_string())
    return df


def split_chronological(data):
    n = len(data)
    if n < 3:
        raise ValueError(f"Data valid hanya {n} baris; tidak cukup untuk train/validation/test.")
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VALIDATION_RATIO)
    return data.iloc[:train_end].copy(), data.iloc[train_end:val_end].copy(), data.iloc[val_end:].copy()


def prepare_model_data(wu, imerg):
    print("\nMenggabungkan data WU dan label IMERG berdasarkan datetime WIB...")
    joined = pd.merge(
        wu,
        imerg[["datetime", "precipitation_mm_30min_est", "imerg_status", "rain"]],
        on="datetime", how="left", validate="one_to_one"
    ).sort_values("datetime").reset_index(drop=True)

    print(f"  Jumlah WU: {len(wu):,}")
    print(f"  Jumlah IMERG: {len(imerg):,}")
    print(f"  Hasil join: {len(joined):,}")
    print(f"  Label tersedia setelah join: {joined['rain'].notna().sum():,}")
    print(f"  Label hilang setelah join: {joined['rain'].isna().sum():,}")
    print("  Timestamp WU tanpa pasangan IMERG:", int((~joined["datetime"].isin(imerg["datetime"])).sum()))
    print("  Missing fitur setelah join:")
    print(joined[FEATURE_COLUMNS].isna().sum().to_string())

    # Simpan hasil join mentah untuk audit sebelum menghapus baris tidak lengkap.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_csv(OUTPUT_DIR / "hasil_join_wu_imerg.csv", index=False)

    model = joined.dropna(subset=FEATURE_COLUMNS + ["rain"]).copy()
    model["rain"] = model["rain"].astype(int)
    model = model.sort_values("datetime").reset_index(drop=True)

    if model.empty:
        raise ValueError(
            "Dataset model kosong setelah dropna. Lihat hasil_join_wu_imerg.csv "
            "dan diagnostik di atas untuk mengetahui kolom/timestamp yang bermasalah."
        )

    train_raw, val_raw, test_raw = split_chronological(model)
    if train_raw.empty or val_raw.empty or test_raw.empty:
        raise ValueError("Salah satu bagian train/validation/test kosong. Periksa jumlah data valid.")

    # Fit scaler hanya pada training untuk mencegah data leakage.
    scaler = StandardScaler()
    train = train_raw.copy()
    val = val_raw.copy()
    test = test_raw.copy()
    train.loc[:, FEATURE_COLUMNS] = scaler.fit_transform(train_raw[FEATURE_COLUMNS])
    val.loc[:, FEATURE_COLUMNS] = scaler.transform(val_raw[FEATURE_COLUMNS])
    test.loc[:, FEATURE_COLUMNS] = scaler.transform(test_raw[FEATURE_COLUMNS])

    train_raw.to_csv(OUTPUT_DIR / "train_raw.csv", index=False)
    val_raw.to_csv(OUTPUT_DIR / "validation_raw.csv", index=False)
    test_raw.to_csv(OUTPUT_DIR / "test_raw.csv", index=False)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)
    model.to_csv(OUTPUT_DIR / "dataset_model_lengkap_raw.csv", index=False)
    joblib.dump(scaler, OUTPUT_DIR / "standard_scaler.pkl")
    return joined, model, train_raw, val_raw, test_raw, train, val, test


def load_open_meteo():
    print("\nMembaca Open-Meteo...")
    check_file(OPEN_METEO_FILE)
    # File yang diberikan memiliki metadata di baris awal dan tabel data
    # hourly utama dengan header pada baris indeks 6 (baris ke-7 Excel).
    raw = pd.read_excel(OPEN_METEO_FILE, header=6)
    required = [
        "time", "temperature_2m (°C)", "relative_humidity_2m (%)",
        "dew_point_2m (°C)", "pressure_msl (hPa)",
        "wind_speed_10m (km/h)", "wind_direction_10m (°)"
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Kolom Open-Meteo tidak ditemukan: {missing}. Kolom tersedia: {list(raw.columns)}")

    df = pd.DataFrame()
    df["datetime"] = pd.to_datetime(raw["time"], errors="coerce")
    df["temperature_c"] = pd.to_numeric(raw["temperature_2m (°C)"], errors="coerce")
    df["humidity_pct"] = pd.to_numeric(raw["relative_humidity_2m (%)"], errors="coerce")
    df["dew_point_c"] = pd.to_numeric(raw["dew_point_2m (°C)"], errors="coerce")
    df["pressure_hpa"] = pd.to_numeric(raw["pressure_msl (hPa)"], errors="coerce")
    df["wind_speed_kmh"] = pd.to_numeric(raw["wind_speed_10m (km/h)"], errors="coerce")
    direction = pd.to_numeric(raw["wind_direction_10m (°)"], errors="coerce")
    radians = np.deg2rad(direction)
    df["wind_sin"] = np.sin(radians)
    df["wind_cos"] = np.cos(radians)

    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    df = df.drop_duplicates("datetime", keep="first").set_index("datetime")
    if df.empty:
        raise ValueError("Tidak ada baris waktu Open-Meteo yang valid.")

    # Interpolasi hourly ke 30 menit untuk fitur kontinu.
    # Arah angin diinterpolasi pada representasi sin/cos, bukan derajat langsung.
    half_hour = pd.date_range(df.index.min(), df.index.max(), freq="30min")
    expanded = df.reindex(df.index.union(half_hour)).sort_index()
    expanded[FEATURE_COLUMNS] = expanded[FEATURE_COLUMNS].interpolate(
        method="time", limit_area="inside"
    )
    result = expanded.reindex(half_hour).dropna(subset=FEATURE_COLUMNS).reset_index()
    result = result.rename(columns={"index": "datetime"})
    result.to_csv(OUTPUT_DIR / "openmeteo_30menit.csv", index=False)
    print(f"  Open-Meteo hourly: {len(df):,}; hasil interval 30 menit: {len(result):,}")
    return result


def save_report(wu, imerg, joined, model, train_raw, val_raw, test_raw, openmeteo):
    def distribution(part):
        return {str(int(k)): int(v) for k, v in part["rain"].value_counts().sort_index().items()}

    report = {
        "project": "Prediksi Hujan 30 Menit ke Depan - Juanda",
        "timezone": TIMEZONE,
        "imerg_version": "V07",
        "imerg_product": "Final Run (sesuai keterangan proyek)",
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "label_rule": "rain=1 jika precipitation_mm_30min_est > 0; rain=0 jika sama dengan 0",
        "source_files": [WU_FILE.name, IMERG_FILE.name, OPEN_METEO_FILE.name],
        "row_counts": {
            "wu": len(wu), "imerg": len(imerg), "joined": len(joined),
            "model_complete": len(model), "train": len(train_raw),
            "validation": len(val_raw), "test": len(test_raw),
            "openmeteo_30min": len(openmeteo)
        },
        "missing_target_after_join": int(joined["rain"].isna().sum()),
        "missing_features_in_join": {c: int(v) for c, v in joined[FEATURE_COLUMNS].isna().sum().items()},
        "class_distribution": {
            "train": distribution(train_raw),
            "validation": distribution(val_raw),
            "test": distribution(test_raw)
        },
        "date_ranges": {
            "train": [str(train_raw.datetime.min()), str(train_raw.datetime.max())],
            "validation": [str(val_raw.datetime.min()), str(val_raw.datetime.max())],
            "test": [str(test_raw.datetime.min()), str(test_raw.datetime.max())]
        },
        "imerg_status_counts": {str(k): int(v) for k, v in imerg["imerg_status"].value_counts(dropna=False).items()},
        "features": FEATURE_COLUMNS,
        "split": "chronological 70/15/15, no shuffle",
        "scaler": "StandardScaler fit only on training set",
        "note": "Open-Meteo diproses terpisah untuk input prediksi, tidak digabung ke data historis training."
    }
    with open(OUTPUT_DIR / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    summary = pd.DataFrame([
        ["WU", len(wu)], ["IMERG", len(imerg)], ["Hasil join", len(joined)],
        ["Model lengkap", len(model)], ["Training", len(train_raw)],
        ["Validation", len(val_raw)], ["Testing", len(test_raw)],
        ["Label hilang setelah join", int(joined["rain"].isna().sum())]
    ], columns=["Keterangan", "Jumlah"])
    summary.to_excel(OUTPUT_DIR / "ringkasan_preprocessing.xlsx", index=False)


def main():
    print("=" * 60)
    print("PREPROCESSING PREDIKSI HUJAN - JUANDA")
    print("=" * 60)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    wu = load_wu()
    imerg = load_imerg()
    joined, model, train_raw, val_raw, test_raw, train, val, test = prepare_model_data(wu, imerg)
    openmeteo = load_open_meteo()
    save_report(wu, imerg, joined, model, train_raw, val_raw, test_raw, openmeteo)

    print("\nPREPROCESSING SELESAI")
    print(f"Jumlah data model: {len(model):,}")
    print(f"Training: {len(train):,} | Validation: {len(val):,} | Testing: {len(test):,}")
    print(f"Semua hasil tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
