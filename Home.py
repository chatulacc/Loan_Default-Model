import streamlit as st

st.set_page_config(page_title="Loan Default Prediction", page_icon="💳", layout="wide")

st.title("💳 Loan Default Prediction System")
st.markdown("---")

st.header("📌 Project Overview")
st.write("""
This project predicts whether a loan applicant will **default** on their loan based on financial and personal details.  
We used **Logistic Regression** for modeling with preprocessing steps:
- Handling categorical variables
- Feature scaling
- Train-test splitting
""")

st.header("📂 Dataset Information")
st.write("""
- Rows: **255,347**
- Columns: **18 (after preprocessing → 24 features)**
- Target: **Default (0 = No Default, 1 = Default)**
""")

st.success("👉 Navigate to the **Prediction Page** using the sidebar to test the model!")
