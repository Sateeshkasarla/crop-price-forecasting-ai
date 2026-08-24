from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from src.crop_forecast import forecast_crop, list_available_crops, train_crop_model

app = FastAPI(title="Crop Price Forecasting API")


class PredictionRequest(BaseModel):
    crop: str
    steps: int = 6


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "crop-price-forecasting"}


@app.get("/crops")
def crops() -> dict:
    return {"crops": list_available_crops()}


@app.post("/train")
def train_model(payload: dict) -> dict:
    crop = payload.get("crop", "rice")
    epochs = int(payload.get("epochs", 25))
    return train_crop_model(crop, epochs=epochs)


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict:
    forecast = forecast_crop(payload.crop, steps=payload.steps)
    return {"crop": payload.crop, "steps": payload.steps, "forecast": forecast}
