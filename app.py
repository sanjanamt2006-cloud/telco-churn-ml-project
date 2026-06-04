import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Telco Churn Predictor", layout="centered")

# Load model
model = joblib.load("models/model.pkl")

st.title("📊 Telco Customer Churn Prediction App")

st.write("Enter customer details to predict churn probability.")

# Input fields (simplified key features)
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Convert input into dataframe
input_df = pd.DataFrame([{
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract": contract,
    "InternetService": internet
}])

# One-hot encoding (must match training style)
input_df = pd.get_dummies(input_df)

# Align columns with model
model_cols = model.feature_names_in_
input_df = input_df.reindex(columns=model_cols, fill_value=0)

# Prediction
if st.button("Predict Churn"):
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer will CHURN (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Customer will NOT churn (Probability: {prob:.2f})")
