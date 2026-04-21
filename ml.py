import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
import matplotlib.pyplot as plt
import PyPDF2
import re
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="CrediPulse", layout="wide")

# ---------------- STYLE ----------------
st.markdown("""
<style>
body {background-color: #f5f7fa;}
h1, h2, h3 {color: #003366;}
</style>
""", unsafe_allow_html=True)

# ---------------- DATABASE ----------------
conn = sqlite3.connect("loan_data.db", check_same_thread=False)
c = conn.cursor()

c.execute('''CREATE TABLE IF NOT EXISTS applicants (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    income REAL,
    credit_score INTEGER,
    loan_amount REAL,
    employment TEXT,
    status TEXT,
    probability REAL,
    timestamp TEXT
)''')
conn.commit()

# ---------------- PDF PARSER ----------------
def extract_pdf_data(file):
    reader = PyPDF2.PdfReader(file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    credit, debit = [], []

    for line in text.split("\n"):
        nums = re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?', line)

        if len(nums) >= 2:
            try:
                c_val = float(nums[-3].replace(",", ""))
                d_val = float(nums[-2].replace(",", ""))

                if c_val > 0:
                    credit.append(c_val)
                if d_val > 0:
                    debit.append(d_val)
            except:
                continue

    amounts = credit + [-d for d in debit]
    return pd.DataFrame(amounts, columns=["Amount"])


# ---------------- CSV CLEANER ----------------
def clean_csv(df):
    if "Amount" in df.columns:
        return df

    elif "Credit (₹)" in df.columns and "Debit (₹)" in df.columns:
        df["Credit (₹)"] = pd.to_numeric(df["Credit (₹)"], errors='coerce').fillna(0)
        df["Debit (₹)"] = pd.to_numeric(df["Debit (₹)"], errors='coerce').fillna(0)

        df["Amount"] = df["Credit (₹)"] - df["Debit (₹)"]
        return df[["Amount"]]

    else:
        st.error("Invalid file format")
        return pd.DataFrame(columns=["Amount"])


# ---------------- CREDIT SCORE ----------------
def estimate_credit_score(df):
    df["Amount"] = pd.to_numeric(df["Amount"], errors='coerce')

    income = df[df["Amount"] > 0]["Amount"].sum()
    expenses = abs(df[df["Amount"] < 0]["Amount"].sum())

    if income == 0:
        return 500, 0, 0

    savings_ratio = (income - expenses) / income
    avg_income = income / 3

    score = 500
    score += savings_ratio * 300

    if avg_income > 50000:
        score += 80
    elif avg_income > 30000:
        score += 50
    else:
        score += 20

    score = int(max(300, min(850, score)))

    return score, avg_income, savings_ratio


# ---------------- EMI ----------------
def calculate_emi(P, annual_rate, n):
    r = annual_rate / (12 * 100)
    return (P * r * (1 + r)**n) / ((1 + r)**n - 1)


# ---------------- ML MODEL ----------------
def generate_training_data(n=2000):
    np.random.seed(42)

    income = np.random.randint(15000, 120000, n)
    credit_score = np.random.randint(300, 850, n)
    emi = np.random.randint(2000, 50000, n)

    dti = (emi / income) * 100
    savings_ratio = np.random.uniform(0.1, 0.8, n)

    X, y = [], []

    for i in range(n):
        X.append([income[i], credit_score[i], emi[i], dti[i], savings_ratio[i]])

        # REALISTIC BANK RULES
        if credit_score[i] >= 700 and dti[i] <= 35:
            y.append(1)
        elif credit_score[i] >= 650 and dti[i] <= 45:
            y.append(1)
        else:
            y.append(0)

    return np.array(X), np.array(y)


def train_model():
    X, y = generate_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    joblib.dump(model, "loan_model.pkl")
    return model


def load_model():
    try:
        return joblib.load("loan_model.pkl")
    except:
        return train_model()


# ---------------- FINAL PREDICTION (FIXED LOGIC) ----------------
def predict_ml(income, score, emi, savings_ratio):

    dti = (emi / income) * 100 if income > 0 else 100

    # 🔥 BANK SAFETY OVERRIDE (IMPORTANT FIX)
    if score >= 720 and dti <= 35:
        return "Eligible", 0.95

    model = load_model()

    features = np.array([[income, score, emi, dti, savings_ratio]])

    prob = model.predict_proba(features)[0][1]
    pred = model.predict(features)[0]

    if pred == 1:
        if prob > 0.7:
            return "Eligible", prob
        else:
            return "Borderline", prob
    else:
        return "Rejected", prob


# ---------------- UI ----------------
st.title("🏦 CrediPulse AI Loan System (ML + Bank Logic)")
st.caption("Smart Credit Risk & Eligibility Engine")

col1, col2 = st.columns([1, 2])

# ---------------- INPUT ----------------
with col1:
    st.subheader("Applicant Info")

    name = st.text_input("Name")
    age = st.slider("Age", 18, 60)
    employment = st.selectbox("Employment", ["Salaried", "Self-Employed"])

    loan_amount = st.number_input("Loan Amount")
    manual_salary = st.number_input("Monthly Salary")

    loan_duration = st.selectbox("Loan Duration", [12, 24, 36, 60])

# ---------------- FILE ----------------
with col2:
    st.subheader("Upload Bank Statement")

    file = st.file_uploader("Upload CSV or PDF", type=["csv", "pdf"])

    if file:

        if file.name.endswith(".csv"):
            raw_df = pd.read_csv(file)
            df = clean_csv(raw_df)
        else:
            df = extract_pdf_data(file)

        st.dataframe(df.head())

        score, calc_income, savings = estimate_credit_score(df)
        income = manual_salary if manual_salary > 0 else calc_income

        emi = calculate_emi(loan_amount, 10, loan_duration)

        st.metric("Income", f"₹{income:.0f}")
        st.metric("Credit Score", score)
        st.metric("EMI", f"₹{emi:.0f}")

        if st.button("Check Eligibility (AI)"):

            status, prob = predict_ml(income, score, emi, savings)

            if status == "Eligible":
                st.success("Approved")
            elif status == "Borderline":
                st.warning("Borderline")
            else:
                st.error("Rejected")

            st.progress(int(prob * 100))

            dti = (emi / income) * 100 if income > 0 else 100
            st.metric("DTI %", f"{dti:.2f}%")

            # GRAPH
            fig, ax = plt.subplots()
            ax.bar(["Income", "EMI"], [income, emi])
            st.pyplot(fig)

            # SAVE TO DB (FIXED)
            c.execute("""
                INSERT INTO applicants 
                (name, age, income, credit_score, loan_amount, employment, status, probability, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                name,
                age,
                income,
                score,
                loan_amount,
                employment,
                status,
                prob,
                str(datetime.now())
            ))

            conn.commit()

st.caption("⚡ CrediPulse AI System v2 - ML + Banking Rules")