import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
import matplotlib.pyplot as plt
import PyPDF2
import re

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
        text += page.extract_text()

    credit = []
    debit = []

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
        st.error("Invalid format. Use Amount OR Credit/Debit columns.")
        return pd.DataFrame(columns=["Amount"])


# ---------------- CREDIT SCORE (DYNAMIC) ----------------
def estimate_credit_score(df):
    df["Amount"] = pd.to_numeric(df["Amount"], errors='coerce')

    income = df[df["Amount"] > 0]["Amount"].sum()
    expenses = abs(df[df["Amount"] < 0]["Amount"].sum())

    if income == 0:
        return 500, 0, 0

    savings_ratio = (income - expenses) / income
    avg_income = income / 3
    expense_ratio = expenses / income

    score = 500

    # Savings behavior
    score += savings_ratio * 300

    # Income strength
    if avg_income > 50000:
        score += 80
    elif avg_income > 30000:
        score += 50
    else:
        score += 20

    # Expense discipline
    if expense_ratio < 0.5:
        score += 70
    elif expense_ratio < 0.7:
        score += 40

    score = int(max(300, min(850, score)))

    return score, avg_income, savings_ratio


# ---------------- EMI ----------------
def calculate_emi(P, annual_rate, n):
    r = annual_rate / (12 * 100)
    return (P * r * (1 + r)**n) / ((1 + r)**n - 1)


# ---------------- ELIGIBILITY ----------------
def predict(income, score, emi):
    dti = (emi / income) * 100 if income > 0 else 100

    if score > 720 and dti < 40:
        return "Eligible", 0.9
    elif score > 600 and dti < 55:
        return "Borderline", 0.65
    else:
        return "Rejected", 0.3


# ---------------- HEADER ----------------
st.title("🏦 CrediPulse")
st.caption("AI-powered Credit Risk & Loan Eligibility Platform")

col1, col2 = st.columns([1, 2])

# ---------------- LEFT PANEL ----------------
with col1:
    st.subheader("👤 Applicant Info")

    name = st.text_input("Name")
    age = st.slider("Age", 18, 60)
    employment = st.selectbox("Employment", ["Salaried", "Self-Employed"])

    loan_amount = st.number_input("Loan Amount", min_value=0)
    manual_salary = st.number_input("Monthly Salary (Optional)", min_value=0)

    loan_duration = st.selectbox("Loan Duration (Months)", [12, 24, 36, 60])

# ---------------- RIGHT PANEL ----------------
with col2:
    st.subheader("📂 Upload Bank Statement")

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

        # EMI
        interest_rate = 10
        emi = calculate_emi(loan_amount, interest_rate, loan_duration)

        # METRICS
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Income", f"₹{income:.0f}")
        m2.metric("Credit Score", score)
        m3.metric("Savings Ratio", f"{savings:.2f}")
        m4.metric("EMI", f"₹{emi:.0f}")

        if st.button("Check Eligibility"):

            status, prob = predict(income, score, emi)

            st.subheader("📊 Loan Decision")

            if status == "Eligible":
                st.success("✅ Eligible")
            elif status == "Borderline":
                st.warning("⚠️ Borderline")
            else:
                st.error("❌ Rejected")

            st.progress(int(prob * 100))

            # ---------------- GRAPHS ----------------
            st.subheader("📊 Financial Analysis")

            income_total = df[df["Amount"] > 0]["Amount"].sum()
            expense_total = abs(df[df["Amount"] < 0]["Amount"].sum())

            # PIE
            fig1, ax1 = plt.subplots()
            ax1.pie(
                [income_total, expense_total],
                labels=["Income", "Expenses"],
                autopct='%1.1f%%'
            )
            st.pyplot(fig1)

            # BAR
            fig2, ax2 = plt.subplots()
            ax2.bar(["Income", "EMI"], [income, emi])
            st.pyplot(fig2)

            # DTI
            dti = (emi / income) * 100 if income > 0 else 100
            st.metric("DTI (%)", f"{dti:.2f}%")
            st.progress(min(int(dti), 100))

            # INSIGHT
            if dti < 30:
                st.success("✔ Low Risk")
            elif dti < 50:
                st.warning("⚠ Medium Risk")
            else:
                st.error("❌ High Risk")

            # SAFE LIMIT
            max_emi = income * 0.4
            max_loan = max_emi * loan_duration
            st.metric("Safe Loan Limit", f"₹{max_loan:.0f}")

            # SAVE
            c.execute(
                "INSERT INTO applicants (name, age, income, credit_score, loan_amount, employment, status, probability, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, age, income, score, loan_amount, employment, status, prob, str(datetime.now()))
            )
            conn.commit()

# ---------------- FOOTER ----------------
st.caption("⚡ CrediPulse — Intelligent Loan Decision System")