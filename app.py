import streamlit as st
import joblib

model = joblib.load("model.pkl")

st.title("Therapy Fee Predictor")

age = st.number_input("Age", 1, 100, 30)
gender = st.selectbox("Gender", ["Female", "Male"])
disorder = st.selectbox("Disorder", ["Anxiety", "Bipolar", "Depression", "OCD"])
severity = st.slider("Severity score", 1, 10, 5)
sessions = st.number_input("Sessions per month", 1, 30, 4)
months = st.number_input("Therapy duration (months)", 1, 60, 6)
hospital = st.number_input("Hospital stay (days)", 0, 100, 0)
medication = st.selectbox("Medication", ["No", "Yes"])

gender_num = {"Female": 0, "Male": 1}[gender]
disorder_num = {"Anxiety": 0, "Bipolar": 1, "Depression": 2, "OCD": 3}[disorder]
med_num = {"No": 0, "Yes": 1}[medication]

if st.button("Predict fee"):
    data = [[age, gender_num, disorder_num, severity, sessions, months, hospital, med_num]]
    fee = model.predict(data)[0]
    st.success(f"Predicted fee: ${fee:,.0f}")
