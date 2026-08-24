from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import load_model


DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "crop_prices.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
FEATURE_COLUMNS = ["price", "rainfall_mm", "temperature_c", "humidity_pct", "demand_index"]
TARGET_COLUMN = "price"
LOOKBACK = 12


def generate_sample_dataset(path: Path | str = DATASET_PATH, months: int = 72) -> pd.DataFrame:
    """Generate a realistic synthetic crop dataset based on seasonal and market drivers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    crops = ["rice", "wheat", "maize", "cotton", "groundnut"]
    rng = np.random.default_rng(42)
    month_index = pd.date_range("2020-01-01", periods=months, freq="MS")
    rows: List[Dict[str, float]] = []

    for crop_idx, crop in enumerate(crops):
        seasonal = 1 + 0.25 * np.sin(np.arange(months) / 12 * 2 * np.pi + crop_idx)
        trend = np.linspace(0.2, 0.8, months) + crop_idx * 0.15
        rainfall = 40 + 32 * np.sin(np.arange(months) / 12 * 2 * np.pi + crop_idx * 0.7) + rng.normal(0, 8, months)
        temperature = 22 + 12 * np.sin(np.arange(months) / 12 * 2 * np.pi + 1.7) + crop_idx * 1.3 + rng.normal(0, 2, months)
        humidity = 55 + 18 * np.cos(np.arange(months) / 12 * 2 * np.pi + crop_idx * 0.9) + rng.normal(0, 5, months)
        demand = 80 + 25 * np.sin(np.arange(months) / 12 * 2 * np.pi + crop_idx * 1.4) + rng.normal(0, 6, months)
        base_price = 1000 + crop_idx * 220 + 160 * seasonal + 140 * trend
        noise = rng.normal(0, 30, months)

        for idx, date in enumerate(month_index):
            price = max(800.0, base_price[idx] + noise[idx] + 0.9 * rainfall[idx] - 1.5 * temperature[idx] + 1.6 * demand[idx])
            rows.append(
                {
                    "date": date,
                    "crop": crop,
                    "price": round(float(price), 2),
                    "rainfall_mm": round(float(max(0, rainfall[idx])), 2),
                    "temperature_c": round(float(temperature[idx]), 2),
                    "humidity_pct": round(float(max(0, humidity[idx])), 2),
                    "demand_index": round(float(max(0, demand[idx])), 2),
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["crop", "date"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_or_create_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return generate_sample_dataset(path)
    df = pd.read_csv(path, parse_dates=['date'])
    if "crop" not in df.columns or "price" not in df.columns:
        raise ValueError("Dataset must contain crop and price columns.")
    # ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df['date']):
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df


def prepare_sequences(df: pd.DataFrame, crop: str, lookback: int = LOOKBACK) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    crop_df = df[df["crop"] == crop].sort_values("date").reset_index(drop=True)
    if len(crop_df) <= lookback:
        raise ValueError(f"Not enough rows for {crop!r} to train. Need at least {lookback + 1} monthly observations.")

    sequence_data = crop_df[FEATURE_COLUMNS].copy()
    X, y = [], []
    for i in range(lookback, len(sequence_data)):
        window = sequence_data.iloc[i - lookback : i].to_numpy()
        X.append(window)
        y.append(sequence_data.iloc[i][TARGET_COLUMN])

    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    return X_arr, y_arr, FEATURE_COLUMNS


def train_crop_model(crop: str, dataset_path: Path | str = DATASET_PATH, epochs: int = 30) -> Dict[str, object]:
    df = load_or_create_dataset(dataset_path)
    X, y, feature_names = prepare_sequences(df, crop)

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    X_2d = X.reshape(-1, X.shape[-1])
    X_scaled_2d = feature_scaler.fit_transform(X_2d)
    X_scaled = X_scaled_2d.reshape(X.shape)
    y_scaled = target_scaler.fit_transform(y.reshape(-1, 1)).ravel()

    model = Sequential(
        [
            Input(shape=(LOOKBACK, len(feature_names))),
            Conv1D(filters=32, kernel_size=3, activation="relu"),
            MaxPooling1D(pool_size=2),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    history = model.fit(X_scaled, y_scaled, validation_split=0.2, epochs=epochs, batch_size=16, verbose=0)

    predictions_scaled = model.predict(X_scaled, verbose=0).ravel()
    predictions = target_scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel()
    actual = y

    metrics = {
        "mae": round(float(mean_absolute_error(actual, predictions)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predictions))), 2),
        "r2": round(float(r2_score(actual, predictions)), 4),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / f"{crop}_cnn_model.keras"
    scaler_path = ARTIFACTS_DIR / f"{crop}_scalers.json"
    model.save(model_path)
    with open(scaler_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "feature_mean": feature_scaler.mean_.tolist(),
                "feature_scale": feature_scaler.scale_.tolist(),
                "target_mean": target_scaler.mean_.tolist(),
                "target_scale": target_scaler.scale_.tolist(),
            },
            fh,
        )

    return {
        "crop": crop,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "features": feature_names,
        "history": history.history,
        "metrics": metrics,
        "last_window": X[-1].tolist(),
    }


def forecast_crop(crop: str, steps: int = 6, dataset_path: Path | str = DATASET_PATH) -> List[float]:
    df = load_or_create_dataset(dataset_path)
    crop_df = df[df["crop"] == crop].sort_values("date").reset_index(drop=True)
    if crop_df.empty:
        raise ValueError(f"No data found for crop: {crop}")

    model_path = ARTIFACTS_DIR / f"{crop}_cnn_model.keras"
    scaler_path = ARTIFACTS_DIR / f"{crop}_scalers.json"
    if not model_path.exists() or not scaler_path.exists():
        train_crop_model(crop, dataset_path)

    model = load_model(model_path)
    with open(scaler_path, "r", encoding="utf-8") as fh:
        scalers = json.load(fh)

    feature_scaler = StandardScaler()
    feature_scaler.mean_ = np.array(scalers["feature_mean"], dtype=np.float32)
    feature_scaler.scale_ = np.array(scalers["feature_scale"], dtype=np.float32)
    target_scaler = StandardScaler()
    target_scaler.mean_ = np.array(scalers["target_mean"], dtype=np.float32)
    target_scaler.scale_ = np.array(scalers["target_scale"], dtype=np.float32)

    recent = crop_df[FEATURE_COLUMNS].tail(LOOKBACK).to_numpy(dtype=np.float32)
    sequence = recent.copy()
    predictions: List[float] = []
    for _ in range(steps):
        window = sequence[-LOOKBACK:]
        shaped = feature_scaler.transform(window.reshape(-1, window.shape[-1])).reshape(1, LOOKBACK, len(FEATURE_COLUMNS))
        pred_scaled = float(model.predict(shaped, verbose=0)[0, 0])
        pred = float(target_scaler.inverse_transform(np.array([[pred_scaled]], dtype=np.float32))[0, 0])
        predictions.append(round(pred, 2))
        last_non_price = window[-1, 1:]
        sequence = np.vstack([sequence, np.asarray([pred, *last_non_price], dtype=np.float32)])

    return predictions


def list_available_crops(dataset_path: Path | str = DATASET_PATH) -> List[str]:
    df = load_or_create_dataset(dataset_path)
    return sorted(df["crop"].unique().tolist())
