# app.py
import streamlit as st
import pandas as pd
import joblib

# Load the trained Random Forest model
rf_model = joblib.load("random_forest_model.pkl")

# Title
st.title("Auto Loan Default Prediction")
st.write("Enter borrower details to predict the likelihood of loan default.")

# Input fields (example features, adjust to your dataset)
loan_amount = st.number_input("Loan Amount", min_value=1000, max_value=1000000, value=50000)
interest_rate = st.number_input("Interest Rate (%)", min_value=0.1, max_value=25.0, value=5.0)
loan_term = st.number_input("Loan Term (months)", min_value=6, max_value=360, value=60)
borrower_income = st.number_input("Borrower Income", min_value=1000, max_value=1000000, value=50000)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)

# Button to predict
if st.button("Predict"):
    # Create input dataframe
    input_data = pd.DataFrame({
        "loan_amount": [loan_amount],
        "interest_rate": [interest_rate],
        "loan_term": [loan_term],
        "borrower_income": [borrower_income],
        "credit_score": [credit_score]
    })

    # Make prediction
    prediction = rf_model.predict(input_data)[0]
    prediction_proba = rf_model.predict_proba(input_data)[0][1]

    # Display results
    if prediction == 1:
        st.error(f"The borrower is likely to default. (Probability: {prediction_proba:.2f})")
    else:
        st.success(f"The borrower is unlikely to default. (Probability: {prediction_proba:.2f})")
