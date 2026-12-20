# ============================================================
# MODEL PREDIKSI HUJAN 30 MENIT KE DEPAN
# Satu model MLP (TensorFlow/Keras) dengan Random Oversampling
#
# Catatan:
# - Random Oversampling hanya diterapkan pada data TRAIN.
# - Data VALIDATION dan TEST tidak diubah.
# - Threshold dipilih berdasarkan F1-score data VALIDATION,
#   lalu threshold yang sama digunakan pada data TEST.
# - Pastikan kolom target pada CSV bernama "rain" (0/1).
# ============================================================

from pathlib import Path
import json
import random
import warnings
import joblib
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import tensorflow as tf
import requests

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ----------------------- KONFIGURASI -------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "HASIL DATA"
OUTPUT_DIR = BASE_DIR / "HASIL MODEL"
SCALER_FILE = DATA_DIR / "standard_scaler.pkl"

LATITUDE = -7.38
LONGITUDE = 112.79
TIMEZONE = "Asia/Jakarta"
PREDICTION_HORIZON_MINUTES = 30
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=-7.38&longitude=112.79"
    "&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,"
    "wind_speed_10m,wind_direction_10m"
    "&current=temperature_2m,relative_humidity_2m,pressure_msl,"
    "wind_speed_10m,wind_direction_10m&timezone=auto"
)

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

TARGET_COLUMN = "rain"

FEATURE_COLUMNS = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "wind_sin",
    "wind_cos",
]

RANDOM_STATE = 42
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE_EARLY_STOPPING = 12
PATIENCE_REDUCE_LR = 5

# -------------------------------------------------------------

def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_dataset(path, split_name):
    if not path.exists():
        raise FileNotFoundError(
            f"File {split_name} tidak ditemukan: {path}\n"
            "Pastikan data.py sudah dijalankan dan file CSV berada di folder HASIL DATA."
        )

    df = pd.read_csv(path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom target '{TARGET_COLUMN}' tidak ditemukan pada {path.name}. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(
            f"Fitur berikut tidak ditemukan pada {path.name}: {missing_features}\n"
            f"Kolom tersedia: {list(df.columns)}"
        )

    # Pastikan fitur dan target numerik.
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid].to_numpy(dtype=np.float32)
    y = y.loc[valid].to_numpy(dtype=np.int32)

    if len(X) == 0:
        raise ValueError(
            f"Tidak ada baris valid pada {path.name}. "
            "Periksa nilai kosong/NaN dan hasil preprocessing data.py."
        )

    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Target harus berupa 0 dan 1, tetapi ditemukan: {sorted(unique_labels)}"
        )

    return X, y


def show_distribution(name, y):
    values, counts = np.unique(y, return_counts=True)
    distribution = {int(v): int(c) for v, c in zip(values, counts)}
    print(f"{name}: {distribution}")


def random_oversample(X, y, seed=RANDOM_STATE):
    """Menyeimbangkan kelas dengan pengambilan sampel ulang kelas minoritas."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)

    if len(classes) != 2:
        raise ValueError(
            "Random Oversampling membutuhkan dua kelas (0 dan 1). "
            f"Kelas yang ditemukan: {classes.tolist()}"
        )

    majority_count = int(np.max(counts))
    indices_by_class = {
        int(cls): np.where(y == cls)[0] for cls in classes
    }

    sampled_indices = []
    for cls in classes:
        class_indices = indices_by_class[int(cls)]
        if len(class_indices) < majority_count:
            extra = rng.choice(
                class_indices,
                size=majority_count - len(class_indices),
                replace=True,
            )
            selected = np.concatenate([class_indices, extra])
        else:
            selected = class_indices.copy()
        sampled_indices.append(selected)

    combined_indices = np.concatenate(sampled_indices)
    rng.shuffle(combined_indices)

    return X[combined_indices], y[combined_indices]


def build_model(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.20),

        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def find_best_threshold(y_true, probabilities):
    """Memilih threshold dengan F1-score tertinggi pada validation."""
    thresholds = np.arange(0.05, 0.951, 0.01)
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, float(best_f1)


def safe_auc(metric_function, y_true, probabilities):
    try:
        return float(metric_function(y_true, probabilities))
    except ValueError:
        return None


def evaluate_model(model, X_val, y_val, X_test, y_test, experiment_dir):
    val_prob = model.predict(X_val, verbose=0).ravel()
    threshold, val_f1 = find_best_threshold(y_val, val_prob)

    test_prob = model.predict(X_test, verbose=0).ravel()
    test_pred = (test_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "threshold_validation": threshold,
        "validation_f1_at_selected_threshold": val_f1,
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, test_pred, zero_division=0)),
        "roc_auc": safe_auc(roc_auc_score, y_test, test_prob),
        "pr_auc": safe_auc(average_precision_score, y_test, test_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    pd.DataFrame(
        cm,
        index=["Aktual_Tidak_Hujan", "Aktual_Hujan"],
        columns=["Prediksi_Tidak_Hujan", "Prediksi_Hujan"],
    ).to_csv(experiment_dir / "confusion_matrix.csv", index=True)

    report = classification_report(
        y_test, test_pred, labels=[0, 1],
        target_names=["Tidak Hujan", "Hujan"],
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(
        experiment_dir / "classification_report.csv", index=True
    )

    pd.DataFrame({
        "y_actual": y_test,
        "probability_rain": test_prob,
        "prediction": test_pred,
    }).to_csv(experiment_dir / "prediksi_test.csv", index=False)

    return metrics


def run_experiment(
    experiment_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    class_weight=None,
):
    print("\n[2/3] Melatih model MLP TensorFlow...")

    experiment_dir = OUTPUT_DIR / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    set_seed()
    model = build_model(X_train.shape[1])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE_EARLY_STOPPING,
            restore_best_weights=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=PATIENCE_REDUCE_LR,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )

    pd.DataFrame(history.history).to_csv(
        experiment_dir / "training_history.csv", index=False
    )

    model.save(experiment_dir / "model_tensorflow.keras")

    metrics = evaluate_model(
        model, X_val, y_val, X_test, y_test, experiment_dir
    )

    with open(experiment_dir / "hasil_evaluasi.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    return {"experiment": experiment_name, **metrics}, model, metrics["threshold_validation"]



def fetch_openmeteo_latest():
    """Ambil kondisi current terbaru dari API Open-Meteo."""
    response = requests.get(OPEN_METEO_URL, timeout=30)
    response.raise_for_status()
    payload = response.json()

    current = payload.get("current")
    if not current:
        raise ValueError("Data current tidak tersedia dari Open-Meteo.")

    temp = float(current["temperature_2m"])
    humidity = float(current["relative_humidity_2m"])
    wind_direction = float(current["wind_direction_10m"])

    # Perhitungan dew point Magnus, sama seperti preprocessing.
    gamma = np.log(humidity / 100.0) + (17.625 * temp / (243.04 + temp))
    dew_point = (243.04 * gamma) / (17.625 - gamma)

    wind_rad = np.deg2rad(wind_direction)
    observation_time = datetime.fromisoformat(current["time"]).replace(
        tzinfo=ZoneInfo(TIMEZONE)
    )
    fetched_time = datetime.now(ZoneInfo(TIMEZONE))

    raw_features = pd.DataFrame([{
        "temperature_c": temp,
        "dew_point_c": dew_point,
        "humidity_pct": humidity,
        "wind_speed_kmh": float(current["wind_speed_10m"]),
        "pressure_hpa": float(current["pressure_msl"]),
        "wind_sin": float(np.sin(wind_rad)),
        "wind_cos": float(np.cos(wind_rad)),
    }], columns=FEATURE_COLUMNS)

    if raw_features.isna().any().any():
        raise ValueError("Ada fitur Open-Meteo yang kosong; prediksi dibatalkan.")

    return raw_features, observation_time, fetched_time


def predict_openmeteo(model, threshold):
    """Skalakan input Open-Meteo dengan scaler training, lalu prediksi hujan."""
    print("[3/3] Mengambil data cuaca terbaru dari Open-Meteo...")

    if not SCALER_FILE.exists():
        raise FileNotFoundError(
            f"Scaler tidak ditemukan: {SCALER_FILE}. "
            "Pastikan standard_scaler.pkl tersedia di folder HASIL DATA."
        )

    raw_features, observation_time, fetched_time = fetch_openmeteo_latest()

    scaler = joblib.load(SCALER_FILE)

    scaled_features = scaler.transform(raw_features[FEATURE_COLUMNS])
    probability = float(model.predict(
        np.asarray(scaled_features, dtype=np.float32), verbose=0
    ).ravel()[0])

    prediction = "Hujan" if probability >= threshold else "Tidak hujan"
    target_time = observation_time + timedelta(minutes=PREDICTION_HORIZON_MINUTES)

    print("\\nPREDIKSI OPEN-METEO TERBARU")
    print(f"Waktu observasi    : {observation_time:%Y-%m-%d %H:%M:%S} WIB")
    print(f"Waktu pengambilan  : {fetched_time.isoformat(timespec='seconds')}")
    print(f"Waktu target       : {target_time:%Y-%m-%d %H:%M:%S} WIB")
    print(f"Probabilitas hujan : {probability:.4f}")
    print(f"Hasil prediksi     : {prediction}")
    print(f"Horizon            : {PREDICTION_HORIZON_MINUTES} menit dari waktu observasi")

    # Simpan hasil prediksi real-time agar dapat dilampirkan pada laporan.
    pd.DataFrame([{
        "observation_time_wib": observation_time.isoformat(),
        "fetch_time_wib": fetched_time.isoformat(timespec="seconds"),
        "target_time_wib": target_time.isoformat(),
        "rain_probability": probability,
        "prediction": prediction,
        "threshold": threshold,
        "horizon_minutes": PREDICTION_HORIZON_MINUTES,
    }]).to_csv(OUTPUT_DIR / "prediksi_openmeteo_terbaru.csv", index=False)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()

    print("=" * 52)
    print("PREDIKSI HUJAN 30 MENIT KE DEPAN")
    print("=" * 52)

    print("[1/3] Memuat dataset...")
    X_train, y_train = load_dataset(TRAIN_FILE, "TRAIN")
    X_val, y_val = load_dataset(VAL_FILE, "VALIDATION")
    X_test, y_test = load_dataset(TEST_FILE, "TEST")

    X_train_ros, y_train_ros = random_oversample(
        X_train, y_train, seed=RANDOM_STATE
    )

    result, model, threshold = run_experiment(
        "random_oversampling_tensorflow",
        X_train_ros, y_train_ros,
        X_val, y_val,
        X_test, y_test,
    )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "hasil_random_oversampling_tensorflow.csv",
        index=False
    )

    print("Evaluasi model selesai.")
    print(
        f"Accuracy: {result['accuracy']:.4f} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1_score']:.4f}"
    )

    predict_openmeteo(model, threshold)
    print(f"\\nHasil tersimpan di: {OUTPUT_DIR}")



if __name__ == "__main__":
    main()
