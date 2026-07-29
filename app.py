"""
app.py
------
Streamlit front-end for the House Price Prediction model.
Replaces the original Tkinter GUI.

Run with:
    streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = "models"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{MODEL_DIR}/model.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    encoder = joblib.load(f"{MODEL_DIR}/encoder.pkl")
    cities = joblib.load(f"{MODEL_DIR}/city_list.pkl")
    metrics = joblib.load(f"{MODEL_DIR}/metrics.pkl")
    return model, scaler, encoder, cities, metrics


model, scaler, encoder, cities, metrics = load_artifacts()

st.title("🏠 House Price Predictor")
st.write("Predict a house's price from its bedrooms, bathrooms, floors, and city.")

st.subheader("Enter house details")

col1, col2 = st.columns(2)
with col1:
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=15, value=3, step=1)
    floors = st.number_input("Floors", min_value=1, max_value=4, value=1, step=1)
with col2:
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=2, step=1)
    city = st.selectbox("City", options=cities)

if st.button("Predict Price", type="primary", use_container_width=True):
    try:
        city_encoded = encoder.transform([city])[0]
        input_df = pd.DataFrame(
            {
                "bedrooms": [bedrooms],
                "bathrooms": [bathrooms],
                "floors": [floors],
                "city": [city_encoded],
            }
        )
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prediction = max(prediction, 0)  # prices can't be negative

        st.success(f"### Predicted Price: ${prediction:,.2f}")
    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.divider()
st.caption(
    "Note: this model only uses bedrooms, bathrooms, floors, and city — "
    "same features as the original project — so predictions are approximate."
)
