import streamlit as st
import numpy as np
import joblib
import os

MODEL_PATH = os.path.join("model", "breast_cancer_model.pkl")

data = joblib.load(MODEL_PATH)
model = data["model"]
scaler = data["scaler"]

st.set_page_config(page_title="Breast Cancer Prediction", layout="centered")

st.title("🩺 Breast Cancer Prediction System")
st.write(
    "This application predicts whether a breast tumor is **Benign or Malignant** "
    "based on selected features. "
    "**For educational purposes only.**"
)

st.sidebar.header("Input Tumor Features")

radius = st.sidebar.number_input("Radius Mean", min_value=0.0, step=0.1)
texture = st.sidebar.number_input("Texture Mean", min_value=0.0, step=0.1)
perimeter = st.sidebar.number_input("Perimeter Mean", min_value=0.0, step=0.1)
area = st.sidebar.number_input("Area Mean", min_value=0.0, step=1.0)
concavity = st.sidebar.number_input("Concavity Mean", min_value=0.0, step=0.01)

if st.button("Predict"):
    input_data = np.array([
        radius,
        texture,
        perimeter,
        area,
        concavity
    ]).reshape(1, -1)

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    result = "Benign" if prediction == 1 else "Malignant"

    st.success(f"Prediction Result: **{result}**")
