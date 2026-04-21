import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import os

# ---------------- CONFIG ----------------
st.set_page_config(page_title="CrediPulse", layout="wide")

# ---------------- LOAD MODEL ----------------
model = joblib.load("loan_model.pkl")
le = joblib.load("label_encoder.pkl")

MODEL_NAME = "Logistic Regression"

DATA_FILE = "applicants_data.csv"

if not os.path.exists(DATA_FILE):
    pd.DataFrame(columns=[
        "Name","Income","CreditScore","LoanAmount","EMI","DTI","Status","Time"
    ]).to_csv(DATA_FILE, index=False)

# ---------------- FUNCTIONS ----------------
def calculate_emi(P, rate, n):
    r = rate / (12 * 100)
    return (P * r * (1 + r)**n) / ((1 + r)**n - 1)

def ml_predict(income, score, loan_amount, emi):
    dti = (emi / income) * 100 if income > 0 else 100
    X = [[income, score, loan_amount, emi, dti]]

    pred = model.predict(X)[0]
    prob = max(model.predict_proba(X)[0])

    status = le.inverse_transform([pred])[0]
    return status, prob, dti

# ---------------- HEADER ----------------
st.title("🏦 CrediPulse")
st.caption("Real-Time AI Loan Eligibility System")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📊 Eligibility Check", "🤖 Model Info", "ℹ️ About"])

# ================= TAB 1 =================
with tab1:
    st.subheader("👤 Enter Applicant Details")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Name")
        income = st.number_input("Monthly Income", min_value=1000)
        credit_score = st.slider("Credit Score", 300, 850)

    with col2:
        loan_amount = st.number_input("Loan Amount", min_value=10000)
        duration = st.selectbox("Loan Duration (Months)", [12, 24, 36, 60])

    emi = calculate_emi(loan_amount, 10, duration)

    # KPI Cards
    k1, k2, k3 = st.columns(3)
    k1.metric("💰 Income", f"₹{income}")
    k2.metric("📉 EMI", f"₹{emi:.0f}")
    k3.metric("📊 Credit Score", credit_score)

    if st.button("🔍 Check Eligibility"):

        status, prob, dti = ml_predict(income, credit_score, loan_amount, emi)

        st.divider()
        st.subheader("📊 Result")

        st.info(f"🤖 Model Used: {MODEL_NAME}")

        # Result Styling
        if status == "Eligible":
            st.success(f"✅ {status}")
        elif status == "Borderline":
            st.warning(f"⚠️ {status}")
        else:
            st.error(f"❌ {status}")

        st.write(f"**Confidence:** {prob*100:.2f}%")
        st.write(f"**DTI Ratio:** {dti:.2f}%")

        # Risk Indicator
        if dti < 30:
            st.success("✔ Low Risk")
        elif dti < 50:
            st.warning("⚠ Medium Risk")
        else:
            st.error("❌ High Risk")

        # Save silently (no display)
        new_data = pd.DataFrame([[name, income, credit_score, loan_amount, emi, dti, status, datetime.now()]],
                                columns=["Name","Income","CreditScore","LoanAmount","EMI","DTI","Status","Time"])

        new_data.to_csv(DATA_FILE, mode='a', header=False, index=False)

# ================= TAB 2 =================
with tab2:
    st.subheader("🤖 Machine Learning Model Details")

    st.info(f"Model Used: {MODEL_NAME}")

    st.markdown("""
    ### 📌 Model Explanation:
    - We use **Logistic Regression**
    - It predicts loan eligibility based on:
        - Income
        - Credit Score
        - Loan Amount
        - EMI
        - DTI Ratio

    ### ⚙️ Why Logistic Regression?
    - Fast and efficient
    - Works well for classification
    - Provides probability output

    ### 📊 Output:
    - Eligible
    - Borderline
    - Rejected
    """)

# ================= TAB 3 =================
with tab3:
    st.subheader("ℹ️ About the System")

    st.markdown("""
    ### 🎯 Objective
    To reduce delays in loan approval by providing **instant ML-based decisions**.

    ### 🚨 Problems in Traditional System
    - Slow approval process  
    - Manual errors  
    - Inconsistent decisions  
    - Customer dissatisfaction  

    ### 💡 Solution
    - Real-time prediction using ML  
    - Automated decision-making  
    - Improved accuracy & fairness  

    ### 🔥 Benefits
    - Faster loan approvals  
    - Reduced fraud risk  
    - Better customer experience  
    """)