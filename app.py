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
    # Ensure `date` column is datetime (robust against CSVs that contain strings)
    if "date" in dataset.columns:
        dataset["date"] = pd.to_datetime(dataset["date"], errors="coerce")
        if dataset["date"].isna().any():
            st.warning("Some date values could not be parsed and are set to NaT.")
    else:
        st.error("Dataset is missing required 'date' column.")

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
        # Determine a safe last date to build the forecast index
        try:
            last_date_candidates = crop_df["date"].dropna()
            if last_date_candidates.empty:
                st.error("No valid dates available for this crop to generate forecast dates.")
            else:
                last_date = pd.to_datetime(last_date_candidates.iloc[-1])
                forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=steps, freq="MS")
                forecast_df = pd.DataFrame({
                    "Month": forecast_index,
                    "Forecasted Price": forecast,
                })
                st.subheader("Forecasted Price")
                st.line_chart(forecast_df.set_index("Month")["Forecasted Price"])
                st.dataframe(forecast_df, use_container_width=True)
        except Exception as e:
            st.error(f"Failed to generate forecast date index: {e}")

    metrics_file = ARTIFACTS_DIR / f"{crop}_scalers.json"
    if metrics_file.exists():
        st.subheader("Saved Model Info")
        st.write(f"Artifacts directory: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
