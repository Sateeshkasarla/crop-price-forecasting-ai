# Crop Price Forecasting AI

This project implements a crop price forecasting system inspired by the published paper "Crop Price Forecasting Utilizing Convolutional Neural Networks". It uses a 1D CNN trained on historical pricing and market/weather signals to predict future crop prices.

## Features

- Synthetic monthly crop-price dataset generation with rainfall, temperature, humidity, and demand
- 1D CNN forecasting model built with TensorFlow/Keras
- Model training and prediction pipeline for individual crops
- Streamlit dashboard for interactive forecasting
- FastAPI service for price prediction requests

## Tech Stack

- Python 3.11+
- TensorFlow
- scikit-learn
- NumPy
- Pandas
- Streamlit
- FastAPI
- Uvicorn

## Project Structure

- `app.py` – Streamlit dashboard
- `api.py` – FastAPI API service
- `main.py` – CLI entry point for train/predict/serve commands
- `src/crop_forecast.py` – dataset generation, training, and forecasting logic
- `data/crop_prices.csv` – generated example dataset
- `artifacts/` – saved trained model and scalers

## Quick Start

1. Create a virtual environment
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Train the model
   ```bash
   python main.py train --crop rice
   ```

4. Launch the Streamlit dashboard
   ```bash
   streamlit run app.py
   ```

5. Start the API service
   ```bash
   python main.py serve --host 0.0.0.0 --port 8000
   ```

## API Examples

- Health check
  ```bash
  curl http://127.0.0.1:8000/health
  ```

- Predict next 6 months for rice
  ```bash
  curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"crop":"rice","steps":6}'
  ```

## Notes

This repository uses a synthetic dataset so the project can run immediately without external downloads. For real-world use, replace the sample CSV with actual agricultural market data and retrain the model.