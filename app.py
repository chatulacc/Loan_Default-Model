import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ===============================
# Load Model & Encoders
# ===============================
rf_model = joblib.load("random_forest_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# Feature lists (must match training)
numeric_features = ['Age', 'Income', 'LoanAmount', 'CreditScore',
                    'MonthsEmployed', 'NumCreditLines', 'InterestRate',
                    'LoanTerm', 'DTIRatio']
categorical_features = ['Education', 'EmploymentType', 'MaritalStatus',
                        'HasMortgage', 'HasDependents', 'LoanPurpose', 'HasCoSigner']

# ===============================
# Streamlit Frontend
# ===============================
st.title("📊 Loan Default Prediction System")
st.write("Fill in the details to predict loan approval risk.")

# Create input fields
inputs = {}
for feature in numeric_features:
    inputs[feature] = st.number_input(f"Enter {feature}", min_value=0.0, step=1.0)

for feature in categorical_features:
    options = label_encoders[feature].classes_
    choice = st.selectbox(f"Select {feature}", options)
    # Encode using same encoder
    inputs[feature] = label_encoders[feature].transform([choice])[0]

# Convert to DataFrame
input_df = pd.DataFrame([inputs])

# ===============================
# Prediction
# ===============================
if st.button("🔮 Predict Loan Risk"):
    prediction = rf_model.predict(input_df)[0]
    prob = rf_model.predict_proba(input_df)[0][1]  # Probability of default

    if prediction == 1:
        st.error(f"❌ Loan likely to DEFAULT. Risk Score: {prob:.2f}")
    else:
        st.success(f"✅ Loan likely to be REPAID. Risk Score: {prob:.2f}")
