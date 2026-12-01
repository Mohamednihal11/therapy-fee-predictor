import streamlit as st
import numpy as np
import joblib
from tensorflow import keras

model = keras.models.load_model("deep_learning/model.keras")
x_scaler = joblib.load("deep_learning/x_scaler.pkl")
y_scaler = joblib.load("deep_learning/y_scaler.pkl")

st.title("Therapy Fee Predictor (Deep Learning)")

age = st.number_input("Age", min_value=1, max_value=100, value=30)
gender = st.number_input("Gender (encoded)", min_value=0, value=0)
disorder = st.number_input("Disorder (encoded)", min_value=0, value=0)
severity = st.number_input("Severity score", value=5.0)
sessions = st.number_input("Sessions per month", min_value=0, value=4)
duration = st.number_input("Therapy duration (months)", min_value=0, value=6)
hospital = st.number_input("Hospital stay (days)", min_value=0, value=0)
medication = st.number_input("Medication (encoded)", min_value=0, value=0)

if st.button("Predict"):
    x = np.array([[age, gender, disorder, severity,
                   sessions, duration, hospital, medication]])
    x_s = x_scaler.transform(x)
    pred = y_scaler.inverse_transform(model.predict(x_s))
    st.success(f"Predicted fee: {pred[0][0]:.2f}")

    