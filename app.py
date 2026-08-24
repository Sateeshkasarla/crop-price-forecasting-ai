from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.crop_forecast import ARTIFACTS_DIR, DATASET_PATH, forecast_crop, generate_sample_dataset, list_available_crops, load_or_create_dataset, train_crop_model


st.set_page_config(page_title="Crop Price Forecasting", layout="wide")


@st.cache_data
def get_dataset(dataset_path: str = str(DATASET_PATH)) -> pd.DataFrame:
    return load_or_create_dataset(dataset_path)


@st.cache_data
def train_and_report(crop: str, dataset_path: str = str(DATASET_PATH)) -> dict:
    return train_crop_model(crop, dataset_path)


def main() -> None:
    st.title("Crop Price Forecasting Dashboard")
    st.caption("A 1D CNN forecasting dashboard inspired by the crop price forecasting paper.")

    dataset = get_dataset()
    crops = list_available_crops(DATASET_PATH)
    crop = st.sidebar.selectbox("Select Crop", crops)

    if st.sidebar.button("Train Model"):
        with st.spinner("Training the CNN forecast model..."):
            result = train_and_report(crop)
        st.success(f"Model trained for {crop}. MAE: {result['metrics']['mae']} | RMSE: {result['metrics']['rmse']} | R²: {result['metrics']['r2']}")

    crop_df = dataset[dataset["crop"] == crop].sort_values("date").reset_index(drop=True)
    if crop_df.empty:
        st.warning("No crop data found. Creating a sample dataset...")
        dataset = generate_sample_dataset(DATASET_PATH)
        crop_df = dataset[dataset["crop"] == crop].sort_values("date").reset_index(drop=True)

    fig_data = crop_df[["date", "price"]].rename(columns={"date": "Month", "price": "Price"})
    st.subheader(f"Historical Price Trend for {crop.title()}")
    st.line_chart(fig_data.set_index("Month")["Price"])

    steps = st.slider("Forecast Horizons (months)", min_value=1, max_value=12, value=6)
    if st.button("Generate Forecast"):
        with st.spinner("Generating the forecast..."):
            forecast = forecast_crop(crop, steps=steps)
        forecast_df = pd.DataFrame({
            "Month": pd.date_range(start=crop_df["date"].iloc[-1] + pd.DateOffset(months=1), periods=steps, freq="MS"),
            "Forecasted Price": forecast,
        })
        st.subheader("Forecasted Price")
        st.line_chart(forecast_df.set_index("Month")["Forecasted Price"])
        st.dataframe(forecast_df, use_container_width=True)

    metrics_file = ARTIFACTS_DIR / f"{crop}_scalers.json"
    if metrics_file.exists():
        st.subheader("Saved Model Info")
        st.write(f"Artifacts directory: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
