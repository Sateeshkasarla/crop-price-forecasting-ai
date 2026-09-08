from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "paper_cnn_crop_price.keras"
ARTIFACT_PATH = ROOT_DIR / "models" / "paper_cnn_preprocessing.joblib"
RAW_REQUIRED_COLUMNS = {
    "state",
    "district",
    "market",
    "commodity",
    "variety",
    "grade",
    "arrivaldate",
    "minprice",
    "maxprice"
}


@st.cache_resource
def load_inference_bundle():
    model = load_model(MODEL_PATH)
    artifacts = joblib.load(ARTIFACT_PATH)
    return model, artifacts


def normalize_column_name(column):
    return "".join(character.lower() for character in str(column) if character.isalnum())


def engineer_uploaded_market_data(frame):
    normalized_columns = {
        normalize_column_name(column): column
        for column in frame.columns
    }
    missing_columns = sorted(RAW_REQUIRED_COLUMNS - set(normalized_columns))
    if missing_columns:
        raise ValueError(
            "This file is not a supported raw market dataset. Missing columns: "
            + ", ".join(missing_columns)
        )

    data = frame.rename(
        columns={normalized_columns[key]: key for key in normalized_columns}
    ).copy()
    data["min_price"] = pd.to_numeric(data["minprice"], errors="coerce")
    data["max_price"] = pd.to_numeric(data["maxprice"], errors="coerce")
    if "modalprice" in data:
        data["modal_price"] = pd.to_numeric(data["modalprice"], errors="coerce")
    data["arrival_date"] = pd.to_datetime(
        data["arrivaldate"],
        errors="coerce",
        dayfirst=True
    )
    data = data.dropna(subset=["arrival_date"]).copy()
    data["month"] = data["arrival_date"].dt.month
    data["year"] = data["arrival_date"].dt.year
    data["day"] = data["arrival_date"].dt.day
    data["day_of_week"] = data["arrival_date"].dt.dayofweek
    data["week_of_year"] = data["arrival_date"].dt.isocalendar().week.astype(int)
    data["quarter"] = data["arrival_date"].dt.quarter

    entity_columns = ["market", "commodity", "variety", "grade"]
    data = data.sort_values(entity_columns + ["arrival_date"])
    groups = data.groupby(entity_columns, sort=False)["modalprice"] if "modalprice" in data else None
    if groups is not None:
        data["lag_1"] = groups.shift(1)
        data["lag_7"] = groups.shift(7)
        data["lag_30"] = groups.shift(30)
        data["rolling_mean_7"] = groups.transform(
            lambda values: values.shift(1).rolling(7).mean()
        )
        data["rolling_std_7"] = groups.transform(
            lambda values: values.shift(1).rolling(7).std()
        )
        data["rolling_max_7"] = groups.transform(
            lambda values: values.shift(1).rolling(7).max()
        )
        data["rolling_min_7"] = groups.transform(
            lambda values: values.shift(1).rolling(7).min()
        )
        data["price_change"] = groups.pct_change()
    else:
        for column in [
            "lag_1", "lag_7", "lag_30", "rolling_mean_7", "rolling_std_7",
            "rolling_max_7", "rolling_min_7", "price_change"
        ]:
            data[column] = 0.0

    data["price_range"] = data["max_price"] - data["min_price"]
    data["price_difference"] = data["price_range"]
    data["price_ratio"] = data["max_price"] / data["min_price"].replace(0, np.nan)
    data = data.replace([np.inf, -np.inf], np.nan)
    return data.sort_values("arrival_date").reset_index(drop=True)


st.set_page_config(
    page_title="Crop price forecast",
    page_icon=":material/agriculture:",
    layout="wide"
)

st.title("Crop price forecast")
st.caption("CNN inference using the paper-inspired multi-source feature pipeline")

try:
    model, artifacts = load_inference_bundle()
except Exception as error:
    st.error(f"The trained model could not be loaded: {error}")
    st.stop()

feature_columns = artifacts["feature_columns"]
window = artifacts["window"]
scaler_X = artifacts["scaler_X"]
scaler_y = artifacts["scaler_y"]

with st.sidebar:
    st.subheader("Model")
    st.write(f"Input window: {window} rows")
    st.write(f"Engineered features: {len(feature_columns)}")
    st.write(f"Sequence identity: {artifacts['sequence_identity']}")
    st.caption("Upload a full raw market CSV or an engineered 7-row sequence.")

template = pd.DataFrame(
    np.zeros((window, len(feature_columns))),
    columns=feature_columns
)

st.subheader("Input data")
st.write("Upload a complete market dataset. The app will build features and use the latest seven rows for one commodity.")

template_csv = template.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download CSV template",
    data=template_csv,
    file_name="cnn_feature_sequence_template.csv",
    mime="text/csv",
    icon=":material/download:"
)

uploaded_file = st.file_uploader(
    "Upload a market dataset",
    type=["csv"],
    help="Raw files should contain State, District, Market, Commodity, Variety, Grade, Arrival_Date, Min_Price, and Max_Price."
)

input_frame = None
raw_market_frame = None
if uploaded_file is not None:
    uploaded_frame = pd.read_csv(uploaded_file)
    normalized_uploaded_columns = {
        normalize_column_name(column)
        for column in uploaded_frame.columns
    }
    if RAW_REQUIRED_COLUMNS.issubset(normalized_uploaded_columns):
        try:
            raw_market_frame = engineer_uploaded_market_data(uploaded_frame)
            commodities = sorted(raw_market_frame["commodity"].dropna().unique())
            selected_commodity = st.selectbox(
                "Commodity to forecast",
                commodities,
                help="The model uses the latest seven observations for this commodity."
            )
            candidate_rows = raw_market_frame[
                raw_market_frame["commodity"] == selected_commodity
            ].sort_values("arrival_date")
            if len(candidate_rows) < window:
                st.error(f"{selected_commodity} has fewer than {window} observations.")
            else:
                input_frame = candidate_rows.tail(window)
                st.caption(f"Using the latest {window} rows from {len(candidate_rows)} {selected_commodity} observations.")
                display_columns = [
                    column for column in [
                        "arrival_date", "market", "commodity", "variety",
                        "grade", "modalprice"
                    ]
                    if column in input_frame.columns
                ]
                st.dataframe(
                    input_frame[display_columns],
                    width="stretch",
                    hide_index=True
                )
        except ValueError as error:
            st.error(str(error))
    elif set(feature_columns).issubset(uploaded_frame.columns):
        input_frame = uploaded_frame.copy()
        st.data_editor(
            input_frame,
            width="stretch",
            num_rows="fixed",
            hide_index=True,
            key="feature_editor"
        )
    else:
        st.error("Upload either a raw market CSV or a CSV containing all engineered CNN feature columns.")
else:
    st.info("Upload a full market CSV to begin.")

with st.container(horizontal=True, horizontal_alignment="right"):
    predict_clicked = st.button(
        "Predict price",
        type="primary",
        icon=":material/analytics:"
    )

if predict_clicked:
    if input_frame is None:
        st.error("Upload a valid dataset before predicting.")
    else:
        try:
            if raw_market_frame is not None:
                default_values = pd.Series(
                    scaler_X.data_min_,
                    index=feature_columns
                )
                ordered_frame = input_frame.reindex(columns=feature_columns)
                ordered_frame = ordered_frame.fillna(default_values)
            else:
                ordered_frame = input_frame[feature_columns]
            ordered_frame = ordered_frame.apply(pd.to_numeric, errors="coerce").fillna(0)
            scaled_values = scaler_X.transform(ordered_frame)
            scaled_values = np.clip(scaled_values, 0.0, 1.0)
            prediction_scaled = model.predict(
                scaled_values.reshape(1, window, len(feature_columns)),
                verbose=0
            ).reshape(-1, 1)
            prediction = float(scaler_y.inverse_transform(prediction_scaled)[0, 0])
            prediction = max(prediction, 0.0)

            st.success("Prediction generated")
            st.metric("Predicted modal price", f"Rs. {prediction:,.2f}")
        except (TypeError, ValueError) as error:
            st.error(f"Feature values must be numeric: {error}")
