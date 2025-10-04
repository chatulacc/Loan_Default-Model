import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load model & scaler
model = pickle.load(open("loan_default_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# --- Page Setup ---
st.set_page_config(page_title="Loan Default Prediction", page_icon="💳", layout="wide")

# --- Title ---
st.title("💳 Loan Default Prediction App")
st.markdown("Use this app to predict whether a loan will **default** based on applicant details.")

st.markdown("---")

# --- Sidebar Inputs ---
st.sidebar.header("⚙️ Enter Applicant Details")

age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=30)
income = st.sidebar.number_input("Income", min_value=0, value=50000)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, value=10000)
credit_score = st.sidebar.number_input("Credit Score", min_value=300, max_value=850, value=650)
months_employed = st.sidebar.number_input("Months Employed", min_value=0, value=12)
num_credit_lines = st.sidebar.number_input("Number of Credit Lines", min_value=0, value=2)
interest_rate = st.sidebar.number_input("Interest Rate (%)", min_value=0.0, value=5.0)
loan_term = st.sidebar.number_input("Loan Term (months)", min_value=6, value=36)
dti_ratio = st.sidebar.number_input("DTI Ratio", min_value=0.0, value=0.3)

education = st.sidebar.selectbox("Education", ["High School", "Bachelor's", "Master's"])
employment = st.sidebar.selectbox("Employment Type", ["Full-time", "Part-time", "Unemployed"])
marital = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"])
mortgage = st.sidebar.selectbox("Has Mortgage", ["Yes", "No"])
dependents = st.sidebar.selectbox("Has Dependents", ["Yes", "No"])
loan_purpose = st.sidebar.selectbox("Loan Purpose", ["Auto", "Business", "Education", "Home", "Other"])
cosigner = st.sidebar.selectbox("Has Co-Signer", ["Yes", "No"])

# --- Encode Categorical Inputs ---
education_map = {"High School": [1,0,0], "Bachelor's": [0,1,0], "Master's": [0,0,1]}
employment_map = {"Full-time": [1,0], "Part-time": [0,1], "Unemployed": [0,0]}
marital_map = {"Single": [1,0], "Married": [0,1], "Divorced": [0,0]}
yesno_map = {"Yes": 1, "No": 0}
purpose_map = {
    "Auto": [1,0,0,0,0],
    "Business": [0,1,0,0,0],
    "Education": [0,0,1,0,0],
    "Home": [0,0,0,1,0],
    "Other": [0,0,0,0,1]
}

input_data = [
    age, income, loan_amount, credit_score, months_employed, num_credit_lines,
    interest_rate, loan_term, dti_ratio,
    *education_map[education], *employment_map[employment],
    *marital_map[marital], yesno_map[mortgage], yesno_map[dependents],
    *purpose_map[loan_purpose], yesno_map[cosigner]
]

# Scale input
features_scaled = scaler.transform([input_data])

# --- Prediction ---
if st.button("🔮 Predict Loan Default"):
    pred = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0][1]  # probability of default

    st.markdown("## Prediction Result")
    if pred == 1:
        st.error(f"❌ Loan will Default (Risk: {proba:.2%})")
    else:
        st.success(f"✅ Loan is Safe (Default Risk: {proba:.2%})")

    # Add a small progress bar visualization
    st.progress(int(proba*100))

    # Visualization: Bar chart of probabilities
    fig, ax = plt.subplots(figsize=(6, 4))
    categories = ['Default', 'No Default']
    probabilities = [proba, 1 - proba]
    colors = ['red' if pred == 1 else 'lightcoral', 'green' if pred == 0 else 'lightgreen']
    bars = ax.bar(categories, probabilities, color=colors)
    ax.set_ylabel('Probability')
    ax.set_title('Loan Default Probability')
    ax.set_ylim(0, 1)

    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{prob:.2%}', ha='center', va='bottom')

    plt.tight_layout()
    st.pyplot(fig)