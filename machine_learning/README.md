# Therapy Fee Predictor

A machine learning project that predicts the therapy fee of a patient from their details.

## Problem
Predict the fee (AMOUNT) using age, gender, disorder, severity score, sessions per month, therapy duration, hospital stay days, and medication.

## Data
- 488 rows after cleaning
- Synthetic (AI-generated) dataset, used for learning
- Converted the fee from text to a number, removed duplicates and missing values, encoded text columns

## Models and Results
- Linear Regression: MAE 99.68, R2 0.93 (best)
- Random Forest: MAE 199.73, R2 0.82
- XGBoost: MAE 202.52, R2 0.82

## Run the App
pip install -r requirements.txt
streamlit run app.py

## Files
- therapy-fee-predictor.ipynb: cleaning, charts, models, evaluation
- app.py: Streamlit app
- model.pkl: saved model
- requirements.txt: libraries needed
- psychology_fees_fee_fixed.csv: dataset
