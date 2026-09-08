from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "paper_cnn_crop_price.keras"
ARTIFACT_PATH = ROOT_DIR / "models" / "paper_cnn_preprocessing.joblib"

model = load_model(MODEL_PATH)
artifacts = joblib.load(ARTIFACT_PATH)
FEATURE_COLUMNS = artifacts["feature_columns"]
WINDOW = artifacts["window"]
scaler_X = artifacts["scaler_X"]
scaler_y = artifacts["scaler_y"]

app = FastAPI(
    title="Crop Price CNN API",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    rows: list[dict[str, float]] = Field(
        ...,
        min_length=WINDOW,
        max_length=WINDOW,
        description="Seven consecutive engineered feature rows."
    )


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "window": WINDOW,
        "feature_count": len(FEATURE_COLUMNS)
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, float | str]:
    missing_columns = sorted(
        set(FEATURE_COLUMNS) - set(request.rows[0])
    )
    unknown_columns = sorted(
        set(request.rows[0]) - set(FEATURE_COLUMNS)
    )

    if missing_columns or unknown_columns:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_columns": missing_columns,
                "unknown_columns": unknown_columns
            }
        )

    try:
        values = pd.DataFrame(
            [
                [row[column] for column in FEATURE_COLUMNS]
                for row in request.rows
            ],
            columns=FEATURE_COLUMNS,
            dtype=np.float32
        )
        scaled_values = scaler_X.transform(values)
        prediction_scaled = model.predict(
            scaled_values.reshape(1, WINDOW, len(FEATURE_COLUMNS)),
            verbose=0
        ).reshape(-1, 1)
        prediction = float(
            scaler_y.inverse_transform(prediction_scaled)[0, 0]
        )
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid feature values: {error}"
        ) from error

    return {
        "predicted_modal_price": max(prediction, 0.0),
        "sequence_identity": artifacts["sequence_identity"]
    }