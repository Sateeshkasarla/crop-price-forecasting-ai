from __future__ import annotations

import argparse
import subprocess

import uvicorn

from src.crop_forecast import DATASET_PATH, forecast_crop, generate_sample_dataset, list_available_crops, train_crop_model


def run_train(crop: str, epochs: int) -> None:
    if not DATASET_PATH.exists():
        generate_sample_dataset(DATASET_PATH)
    result = train_crop_model(crop, DATASET_PATH, epochs=epochs)
    print(f"Training complete for {crop}.")
    print(f"MAE: {result['metrics']['mae']}, RMSE: {result['metrics']['rmse']}, R2: {result['metrics']['r2']}")


def run_predict(crop: str, steps: int) -> None:
    if not DATASET_PATH.exists():
        generate_sample_dataset(DATASET_PATH)
    forecast = forecast_crop(crop, steps=steps)
    print(f"Forecast for {crop}:")
    for idx, value in enumerate(forecast, start=1):
        print(f"  month {idx}: {value:.2f}")


def run_streamlit() -> None:
    subprocess.run(["streamlit", "run", "app.py"], check=True)


def run_api(host: str, port: int) -> None:
    uvicorn.run("api:app", host=host, port=port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop Price Forecasting CLI")
    parser.add_argument("command", nargs="?", choices=["train", "predict", "streamlit", "serve"], default="train")
    parser.add_argument("--crop", default="rice")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "train":
        run_train(args.crop, args.epochs)
    elif args.command == "predict":
        run_predict(args.crop, args.steps)
    elif args.command == "streamlit":
        run_streamlit()
    elif args.command == "serve":
        run_api(args.host, args.port)


if __name__ == "__main__":
    main()
