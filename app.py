import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Loan Default Prediction", layout="wide")
st.title("🏦 Loan Default Prediction App")
st.markdown("Predict whether a loan applicant is likely to default using Decision Tree Model")

# Load model
model = joblib.load("loan_default_dt_model.pkl")


import streamlit as st

st.title("🏦 Loan Default Prediction")
st.markdown("Predict if a customer is likely to default on their loan")

# Columns for input fields
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Income", min_value=0, value=50000)
    loan_amount = st.number_input("Loan Amount", min_value=0, value=20000)

with col2:
    credit_score = st.number_input("Credit Score", min_value=0, max_value=850, value=650)
    months_employed = st.number_input("Months Employed", min_value=0, value=24)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=1.0, value=0.3)

education = st.selectbox("Education", ["High School", "Master's", "PhD"])
employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"])
marital_status = st.selectbox("Marital Status", ["Single", "Married"])
has_mortgage = st.selectbox("Has Mortgage?", ["Yes", "No"])
has_dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
loan_purpose = st.selectbox("Loan Purpose", ["Home", "Business", "Education", "Other"])
has_cosigner = st.selectbox("Has Co-Signer?", ["Yes", "No"])


if st.button("Predict"):
    # Convert inputs to model-ready format
    # Example: create dataframe and preprocess
    input_data = {
        "Age": [age],
        "Income": [income],
        "LoanAmount": [loan_amount],
        "CreditScore": [credit_score],
        "MonthsEmployed": [months_employed],
        "DTIRatio": [dti_ratio],
        "Education_High School": [1 if education=="High School" else 0],
        "Education_Master's": [1 if education=="Master's" else 0],
        "Education_PhD": [1 if education=="PhD" else 0],
        # similarly for other categorical dummy variables...
    }
    import pandas as pd
    input_df = pd.DataFrame(input_data)
    
    # Load model and make prediction
    import joblib
    model = joblib.load("loan_default_dt_model.pkl")
    pred = model.predict(input_df)
    
    if pred[0] == 0:
        st.success("✅ Loan is likely to be repaid")
    else:
        st.error("⚠️ Loan may default")


import matplotlib.pyplot as plt
import seaborn as sns

feat_importances = pd.read_csv("feature_importance.csv")  # or from your model
plt.figure(figsize=(10,5))
sns.barplot(x="Importance", y="Feature", data=feat_importances.sort_values(by="Importance", ascending=False))
st.pyplot(plt)


tab1, tab2 = st.tabs(["Prediction", "Feature Importance"])

with tab1:
    st.write("Input details and predict here")

with tab2:
    st.write("Feature importance chart")
