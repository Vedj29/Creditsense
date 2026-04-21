import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import PyPDF2

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CreditSense · Loan Analyzer",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  GLOBAL STYLES
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --navy:   #0a1628;
    --navy2:  #0f2044;
    --gold:   #c9a84c;
    --gold2:  #f0d080;
    --silver: #a8b8d0;
    --border: rgba(201,168,76,0.18);
    --green:  #2ecc8e;
    --amber:  #f0a500;
    --red:    #e05252;
    --white:  #eef2f8;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: var(--navy) !important;
    color: var(--white) !important;
}

#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background:
        radial-gradient(ellipse at 10% 20%, rgba(201,168,76,0.07) 0%, transparent 50%),
        radial-gradient(ellipse at 90% 80%, rgba(46,204,142,0.05) 0%, transparent 50%),
        linear-gradient(160deg, #0a1628 0%, #0d1e3a 50%, #0a1628 100%) !important;
}

.brand-header {
    display: flex; align-items: center; gap: 16px;
    padding: 28px 0 8px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 28px;
}
.brand-logo {
    width: 52px; height: 52px;
    background: linear-gradient(135deg, var(--gold), var(--gold2));
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 26px;
    box-shadow: 0 4px 20px rgba(201,168,76,0.3);
}
.brand-name {
    font-family: 'Playfair Display', serif !important;
    font-size: 28px; font-weight: 700;
    color: var(--white) !important;
    letter-spacing: 0.5px;
}
.brand-tagline {
    font-size: 12px; color: var(--gold);
    letter-spacing: 2.5px;
    text-transform: uppercase; margin-top: 2px;
}

h1,h2,h3 { font-family: 'Playfair Display', serif !important; }

.section-label {
    font-size: 11px; letter-spacing: 2.5px;
    text-transform: uppercase; color: var(--gold);
    font-weight: 600; margin-bottom: 12px;
    padding-bottom: 8px; border-bottom: 1px solid var(--border);
}

.decision-eligible {
    background: linear-gradient(135deg,rgba(46,204,142,0.15),rgba(46,204,142,0.05));
    border: 1px solid rgba(46,204,142,0.4); border-left: 4px solid var(--green);
    border-radius: 14px; padding: 20px 24px; margin: 16px 0;
}
.decision-borderline {
    background: linear-gradient(135deg,rgba(240,165,0,0.15),rgba(240,165,0,0.05));
    border: 1px solid rgba(240,165,0,0.4); border-left: 4px solid var(--amber);
    border-radius: 14px; padding: 20px 24px; margin: 16px 0;
}
.decision-rejected {
    background: linear-gradient(135deg,rgba(224,82,82,0.15),rgba(224,82,82,0.05));
    border: 1px solid rgba(224,82,82,0.4); border-left: 4px solid var(--red);
    border-radius: 14px; padding: 20px 24px; margin: 16px 0;
}
.decision-title { font-family:'Playfair Display',serif; font-size:22px; margin:0 0 4px 0; }
.decision-sub   { font-size:13px; color:var(--silver); margin:0; }

.insight-box {
    border-radius: 12px; padding: 14px 18px; margin: 8px 0;
    font-size: 13px; line-height: 1.6; border-left: 3px solid;
}
.insight-low  { background: rgba(46,204,142,0.08);  border-color: var(--green); }
.insight-mid  { background: rgba(240,165,0,0.08);   border-color: var(--amber); }
.insight-high { background: rgba(224,82,82,0.08);   border-color: var(--red); }

.stTextInput input, .stNumberInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--white) !important;
}
.stSelectbox > div > div {
    background: rgba(15,32,68,0.9) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 14px !important;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, var(--gold), #b8922a) !important;
    color: var(--navy) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700 !important; font-size: 14px !important;
    letter-spacing: 1.5px !important; text-transform: uppercase !important;
    border: none !important; border-radius: 12px !important;
    padding: 14px 28px !important;
    box-shadow: 0 4px 20px rgba(201,168,76,0.3) !important;
    transition: all 0.25s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 30px rgba(201,168,76,0.45) !important;
}
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
}
[data-testid="stMetricValue"] { color: var(--gold2) !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: var(--silver) !important; font-size: 11px !important; }
.stProgress > div > div {
    background: linear-gradient(90deg, var(--gold), var(--gold2)) !important;
    border-radius: 8px !important;
}
.stProgress { background: rgba(255,255,255,0.08) !important; border-radius: 8px !important; }
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  DATABASE  — safe schema migration
# ─────────────────────────────────────────────
conn = sqlite3.connect("loan_data.db", check_same_thread=False)
c = conn.cursor()

# 1. Create table with full schema if it doesn't exist yet
c.execute('''CREATE TABLE IF NOT EXISTS applicants (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT,
    age           INTEGER,
    income        REAL,
    credit_score  INTEGER,
    loan_amount   REAL,
    employment    TEXT,
    dti           REAL,
    status        TEXT,
    probability   REAL,
    timestamp     TEXT
)''')
conn.commit()

# 2. Add any columns that are missing from older DB files (non-destructive migration)
c.execute("PRAGMA table_info(applicants)")
existing_col_names = {row[1] for row in c.fetchall()}

required_cols = {
    "dti":         "ALTER TABLE applicants ADD COLUMN dti REAL DEFAULT 0",
    "age":         "ALTER TABLE applicants ADD COLUMN age INTEGER DEFAULT 0",
    "employment":  "ALTER TABLE applicants ADD COLUMN employment TEXT DEFAULT ''",
    "probability": "ALTER TABLE applicants ADD COLUMN probability REAL DEFAULT 0",
}
for col, sql in required_cols.items():
    if col not in existing_col_names:
        c.execute(sql)
conn.commit()

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def extract_pdf_data(file):
    reader = PyPDF2.PdfReader(file)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    amounts = []
    for line in text.split("\n"):
        try:
            amounts.append(float(line.strip().replace(",", "")))
        except:
            pass
    return pd.DataFrame(amounts, columns=["Amount"])

def estimate_credit_score(df):
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    income   = df[df["Amount"] > 0]["Amount"].sum()
    expenses = abs(df[df["Amount"] < 0]["Amount"].sum())
    if income == 0:
        return 500, 0, 0
    savings_ratio = (income - expenses) / income
    avg_income    = income / 3
    if   savings_ratio > 0.4: score = 750
    elif savings_ratio > 0.2: score = 680
    elif savings_ratio > 0:   score = 620
    else:                     score = 550
    return score, avg_income, savings_ratio

def calculate_emi(P, annual_rate, n):
    r = annual_rate / 1200
    if r == 0 or n == 0:
        return P / max(n, 1)
    return (P * r * (1 + r)**n) / ((1 + r)**n - 1)

def predict(income, score, emi):
    dti = (emi / income) * 100 if income > 0 else 100
    if   score > 700 and income > 25000 and dti < 50: return "Eligible",   0.85, dti
    elif score > 600:                                  return "Borderline", 0.60, dti
    else:                                              return "Rejected",   0.30, dti

def score_band(score):
    if score >= 750: return "Excellent", "#2ecc8e"
    if score >= 700: return "Good",      "#6ec6f0"
    if score >= 650: return "Fair",      "#f0a500"
    if score >= 600: return "Poor",      "#e07c52"
    return "Very Poor", "#e05252"

# ─────────────────────────────────────────────
#  CHART HELPERS
# ─────────────────────────────────────────────
NAVY, GOLD, SILVER = "#0f2044", "#c9a84c", "#a8b8d0"

def dark_fig(figsize=(6, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.tick_params(colors=SILVER, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3560")
    ax.xaxis.label.set_color(SILVER)
    ax.yaxis.label.set_color(SILVER)
    ax.title.set_color(GOLD)
    return fig, ax

def chart_income_expense(income_total, expense_total):
    fig, ax = dark_fig((5, 5))
    wedges, texts, autotexts = ax.pie(
        [income_total, expense_total],
        labels=["Income", "Expenses"],
        colors=["#2ecc8e", "#e05252"],
        explode=(0.04, 0), autopct="%1.1f%%", startangle=90,
        textprops={"color": SILVER, "fontsize": 10},
        wedgeprops={"linewidth": 2, "edgecolor": NAVY},
    )
    for at in autotexts:
        at.set_color(NAVY); at.set_fontweight("bold")
    ax.set_title("Income vs Expenses", pad=14)
    fig.tight_layout()
    return fig

def chart_emi_vs_income(income, emi, max_emi):
    fig, ax = dark_fig((5, 4))
    bars = ax.bar(
        ["Monthly\nIncome", "EMI\nRequired", "Max Safe\nEMI"],
        [income, emi, max_emi],
        color=["#2ecc8e", "#e05252" if emi > max_emi else GOLD, "#c9a84c"],
        width=0.5, edgecolor=NAVY, linewidth=1.5,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + income * 0.01,
                f"Rs.{h:,.0f}", ha="center", va="bottom",
                color=SILVER, fontsize=9, fontweight="600")
    ax.set_title("EMI vs Income Breakdown", pad=14)
    ax.set_ylabel("Amount (Rs.)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))
    fig.tight_layout()
    return fig

def chart_dti_gauge(dti):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={"polar": True})
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    zones = [(0, 30, "#2ecc8e"), (30, 50, "#f0a500"), (50, 100, "#e05252")]
    for lo, hi, col in zones:
        t0 = np.pi * (1 - hi / 100)
        t1 = np.pi * (1 - lo / 100)
        ax.fill_between(np.linspace(t0, t1, 50), 0.7, 1.0, color=col, alpha=0.85)
    needle = np.pi * (1 - min(dti, 100) / 100)
    ax.annotate("", xy=(needle, 0.95), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2, mutation_scale=14))
    ax.set_ylim(0, 1.1)
    ax.set_theta_zero_location("W")
    ax.set_theta_direction(1)
    ax.set_axis_off()
    ax.text(0, -0.18, f"DTI: {dti:.1f}%", ha="center", va="center",
            color=SILVER, fontsize=13, fontweight="700", transform=ax.transData)
    for ang, lbl in [(np.pi, "0%"), (np.pi * 0.7, "30%"), (np.pi * 0.5, "50%"), (0, "100%")]:
        ax.text(ang, 1.18, lbl, ha="center", va="center", color=SILVER, fontsize=8)
    fig.tight_layout()
    return fig

def chart_amortization(P, annual_rate, n):
    r = annual_rate / 1200
    balance = P
    principals, interests, balances = [], [], []
    emi = calculate_emi(P, annual_rate, n)
    for _ in range(n):
        interest  = balance * r
        principal = emi - interest
        balance   = max(balance - principal, 0)
        principals.append(principal)
        interests.append(interest)
        balances.append(balance)
    fig, ax = dark_fig((6, 3.5))
    months = list(range(1, n + 1))
    ax.stackplot(months, interests, principals,
                 labels=["Interest", "Principal"],
                 colors=["#e05252", "#2ecc8e"], alpha=0.85)
    ax2 = ax.twinx()
    ax2.plot(months, balances, color=GOLD, lw=2, label="Outstanding Balance")
    ax2.tick_params(colors=SILVER, labelsize=9)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#1e3560")
    ax2.set_ylabel("Balance (Rs.)", color=SILVER)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))
    ax.set_title("Loan Amortization Schedule", pad=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Payment Split (Rs.)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2,
              loc="upper right", labelcolor=SILVER,
              facecolor=NAVY, edgecolor="#1e3560", fontsize=9)
    fig.tight_layout()
    return fig

def chart_score_trend(score):
    np.random.seed(42)
    months = ["5 mo ago", "4 mo ago", "3 mo ago", "2 mo ago", "1 mo ago", "Now"]
    base   = max(score - 60, 400)
    trend  = np.sort(np.random.randint(base, score, 5)).tolist() + [score]
    fig, ax = dark_fig((6, 3))
    ax.fill_between(months, trend, alpha=0.15, color=GOLD)
    ax.plot(months, trend, color=GOLD, lw=2.5, marker="o", markersize=6,
            markerfacecolor=NAVY, markeredgecolor=GOLD, markeredgewidth=2)
    ax.set_title("Credit Score Trend (6 Months)", pad=12)
    ax.set_ylabel("Score")
    for m, v in zip(months, trend):
        ax.annotate(str(v), (m, v), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=SILVER, fontsize=8)
    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────
#  BRAND HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="brand-header">
  <div class="brand-logo">💎</div>
  <div>
    <div class="brand-name">CreditSense</div>
    <div class="brand-tagline">Smart Loan Intelligence Platform · v2.1</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  3-COLUMN LAYOUT
# ─────────────────────────────────────────────
left, mid, right = st.columns([1.1, 1.6, 1.3], gap="large")

# ════════════════════════════════════════════
#  LEFT — Applicant Profile
# ════════════════════════════════════════════
with left:
    st.markdown('<div class="section-label">Applicant Profile</div>', unsafe_allow_html=True)

    name       = st.text_input("Full Name", placeholder="e.g. Rahul Sharma")
    age        = st.slider("Age", 18, 65, 30)
    employment = st.selectbox("Employment Type",
                              ["Salaried", "Self-Employed", "Business Owner", "Freelancer"])

    st.markdown('<div class="section-label" style="margin-top:18px">Salary & Loan Details</div>',
                unsafe_allow_html=True)

    monthly_salary = st.number_input(
        "Monthly Take-Home Salary (Rs.) *",
        min_value=0, step=1000, value=0,
        help="Your net monthly income. Used directly for DTI and eligibility calculation."
    )

    loan_amount   = st.number_input("Loan Amount (Rs.)", min_value=0, step=10000, value=500000)
    loan_duration = st.selectbox(
        "Repayment Tenure",
        [12, 24, 36, 48, 60, 84, 120],
        format_func=lambda x: f"{x} months  ({x//12} yr{'s' if x//12>1 else ''})"
    )
    interest_rate = st.slider("Annual Interest Rate (%)", 7.0, 24.0, 10.5, step=0.25)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;color:#a8b8d0;line-height:1.8">
    * Salary is required for assessment.<br>
    Uploading a bank statement additionally validates income and refines the credit score estimate.
    All data is stored locally.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  MID — Upload + Results
# ════════════════════════════════════════════
with mid:
    st.markdown('<div class="section-label">Bank Statement (Optional — deepens analysis)</div>',
                unsafe_allow_html=True)

    file = st.file_uploader("Upload Bank Statement CSV or PDF", type=["csv", "pdf"])

    # Resolve income & credit score
    if file:
        df = pd.read_csv(file) if file.name.endswith(".csv") else extract_pdf_data(file)
        df["Amount"] = pd.to_numeric(df.get("Amount", df.iloc[:, 0]), errors="coerce")
        with st.expander("Preview Statement", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
        score_stmt, calc_income, savings = estimate_credit_score(df)
        income  = monthly_salary if monthly_salary > 0 else calc_income
        score   = score_stmt
        source  = "Salary input" if monthly_salary > 0 else "Auto-detected from statement"
    else:
        income  = monthly_salary
        score   = 650 if monthly_salary > 0 else 0
        savings = 0.0
        source  = "Salary input"
        df      = None

    if income > 0 and loan_amount > 0:
        emi      = calculate_emi(loan_amount, interest_rate, loan_duration)
        max_emi  = income * 0.4
        max_loan = max_emi * loan_duration
        band_label, band_color = score_band(score)

        st.markdown('<div class="section-label" style="margin-top:16px">Financial Summary</div>',
                    unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Monthly Income",  f"Rs.{income:,.0f}", help=f"Source: {source}")
        k2.metric("Credit Score",    f"{score}  ({band_label})")
        k3.metric("Monthly EMI",     f"Rs.{emi:,.0f}")
        k4.metric("Savings Ratio",   f"{savings:.0%}" if savings else "N/A")

        st.markdown("---")

        if st.button("Run Eligibility Assessment"):
            status, prob, dti = predict(income, score, emi)

            icons   = {"Eligible": "Eligible", "Borderline": "Borderline", "Rejected": "Rejected"}
            icon_e  = {"Eligible": "✅", "Borderline": "⚠️", "Rejected": "❌"}
            subs    = {
                "Eligible":   "Application meets all lending criteria. Proceed to documentation.",
                "Borderline": "Conditionally qualifiable. A guarantor or collateral may strengthen the case.",
                "Rejected":   "Current profile does not meet minimum requirements. See recommendations below.",
            }
            css_map = {"Eligible": "eligible", "Borderline": "borderline", "Rejected": "rejected"}

            st.markdown(f"""
            <div class="decision-{css_map[status]}">
              <div class="decision-title">{icon_e[status]}&nbsp; {status}</div>
              <div class="decision-sub">{subs[status]}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"**Approval Confidence: {prob*100:.0f}%**")
            st.progress(int(prob * 100))

            # Charts
            st.markdown('<div class="section-label" style="margin-top:20px">Visual Analytics</div>',
                        unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                if df is not None:
                    inc_t = df[df["Amount"] > 0]["Amount"].sum()
                    exp_t = abs(df[df["Amount"] < 0]["Amount"].sum())
                    st.pyplot(chart_income_expense(inc_t, exp_t))
                    st.markdown("""
                    <div class="insight-box insight-low">
                    <b>Income vs Expense</b> — Healthy finances keep expenses below 70% of income.
                    A larger income slice signals strong repayment capacity.
                    </div>""", unsafe_allow_html=True)
                else:
                    st.info("Upload a bank statement to see income vs expense breakdown.")

            with c2:
                st.pyplot(chart_emi_vs_income(income, emi, max_emi))
                st.markdown("""
                <div class="insight-box insight-mid">
                <b>EMI Affordability</b> — The safe EMI ceiling is 40% of monthly income.
                An EMI above this level significantly raises default risk.
                </div>""", unsafe_allow_html=True)

            st.pyplot(chart_dti_gauge(dti))
            st.markdown("""
            <div class="insight-box insight-low">
            <b>DTI Gauge</b> — Green zone (<=30%): comfortable. Amber (30-50%): manageable with care.
            Red (>50%): high risk — most lenders decline above this threshold.
            </div>""", unsafe_allow_html=True)

            st.pyplot(chart_amortization(loan_amount, interest_rate, loan_duration))
            st.markdown("""
            <div class="insight-box insight-low">
            <b>Amortization</b> — Early payments are interest-heavy; the principal share grows over time.
            Prepaying in the first third of tenure maximises interest savings.
            </div>""", unsafe_allow_html=True)

            # Risk Intelligence
            st.markdown('<div class="section-label" style="margin-top:18px">Risk Intelligence</div>',
                        unsafe_allow_html=True)

            risk_items = []
            if dti < 30:
                risk_items.append(("low",  "Low DTI",          f"Debt burden ({dti:.1f}%) is well within safe limits."))
            elif dti < 50:
                risk_items.append(("mid",  "Moderate DTI",     f"Debt burden ({dti:.1f}%) is manageable but leaves little cushion."))
            else:
                risk_items.append(("high", "High DTI",          f"Debt burden ({dti:.1f}%) exceeds safe limits — reduce loan or extend tenure."))

            if savings > 0.3:
                risk_items.append(("low",  "Strong Savings",   f"You save {savings:.0%} of income — excellent financial discipline."))
            elif savings > 0.1:
                risk_items.append(("mid",  "Moderate Savings", f"Savings ratio {savings:.0%} is acceptable but can be improved."))
            elif df is not None:
                risk_items.append(("high", "Low Savings",       f"Savings ratio {savings:.0%} suggests a limited financial buffer."))

            if score >= 700:
                risk_items.append(("low",  "Good Credit",      f"Score {score} ({band_label}) qualifies for prime interest rates."))
            elif score >= 620:
                risk_items.append(("mid",  "Average Credit",   f"Score {score} may attract higher rates or require collateral."))
            else:
                risk_items.append(("high", "Weak Credit",       f"Score {score} needs improvement. Consistent on-time payments help."))

            if dti > 50:
                new_n   = loan_duration + 24
                new_emi = calculate_emi(loan_amount, interest_rate, new_n)
                risk_items.append(("mid", "Suggestion",
                    f"Extending tenure to {new_n} months reduces EMI to Rs.{new_emi:,.0f} (saves Rs.{emi-new_emi:,.0f}/mo)."))

            for level, title, desc in risk_items:
                st.markdown(f"""
                <div class="insight-box insight-{level}">
                <b>{title}</b> — {desc}
                </div>""", unsafe_allow_html=True)

            st.markdown("---")
            sl1, sl2 = st.columns(2)
            sl1.metric("Safe Loan Ceiling",      f"Rs.{max_loan:,.0f}",
                       help="Max loan keeping EMI within 40% of income")
            sl2.metric("Total Interest Payable", f"Rs.{(emi*loan_duration - loan_amount):,.0f}")

            # ── DB INSERT: 10 named values, matching 10 data columns ──
            c.execute(
                """INSERT INTO applicants
                   (name, age, income, credit_score, loan_amount, employment,
                    dti, status, probability, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, age, income, score, loan_amount, employment,
                 round(dti, 2), status, prob, str(datetime.now()))
            )
            conn.commit()
            st.success("Application record saved successfully.")

    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:#a8b8d0;font-size:14px">
          <div style="font-size:40px;margin-bottom:12px">💡</div>
          Enter your <b>Monthly Salary</b> on the left panel to begin.<br>
          <span style="font-size:12px;opacity:0.6">Optionally upload a bank statement for deeper credit analysis.</span>
        </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  RIGHT — Live EMI + Score + History
# ════════════════════════════════════════════
with right:
    st.markdown('<div class="section-label">Live EMI Calculator</div>', unsafe_allow_html=True)

    if loan_amount > 0:
        live_emi  = calculate_emi(loan_amount, interest_rate, loan_duration)
        total_pay = live_emi * loan_duration
        total_int = total_pay - loan_amount
        st.markdown(f"""
        <div style="background:rgba(201,168,76,0.08);border:1px solid rgba(201,168,76,0.25);
                    border-radius:14px;padding:18px;margin-bottom:16px">
          <div style="font-size:11px;letter-spacing:2px;text-transform:uppercase;
                      color:#c9a84c;margin-bottom:10px">EMI Breakdown</div>
          <div style="font-size:30px;font-weight:700;color:#f0d080">
            Rs.{live_emi:,.0f}
            <span style="font-size:14px;color:#a8b8d0">/month</span>
          </div>
          <div style="font-size:12px;color:#a8b8d0;margin-top:10px;line-height:1.9">
            Total Repayable &nbsp;·&nbsp; <b style="color:#eef2f8">Rs.{total_pay:,.0f}</b><br>
            Interest Cost &nbsp;&nbsp;&nbsp;&nbsp;·&nbsp; <b style="color:#e05252">Rs.{total_int:,.0f}</b><br>
            Principal &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;·&nbsp; <b style="color:#2ecc8e">Rs.{loan_amount:,.0f}</b><br>
            Rate &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;·&nbsp; <b style="color:#eef2f8">{interest_rate}% p.a.</b>
          </div>
        </div>""", unsafe_allow_html=True)

    if file and income > 0:
        st.markdown('<div class="section-label">Credit Score Trend</div>', unsafe_allow_html=True)
        st.pyplot(chart_score_trend(score))
        band_label, band_color = score_band(score)
        st.markdown(f"""
        <div style="text-align:center;margin:-8px 0 14px 0">
          <span style="font-size:32px;font-weight:700;color:{band_color}">{score}</span>
          <span style="font-size:13px;color:#a8b8d0"> / 850 &nbsp;·&nbsp; {band_label}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:11px;letter-spacing:2.5px;text-transform:uppercase;color:#c9a84c;
                font-weight:600;margin-bottom:10px;padding-bottom:8px;
                border-bottom:1px solid rgba(201,168,76,0.18);margin-top:8px">
      Score Band Reference
    </div>
    <table style="width:100%;font-size:12px;border-collapse:collapse;color:#a8b8d0">
      <tr><td style="padding:5px 0;color:#2ecc8e;font-size:16px">&#9679;</td><td>750 – 850</td><td style="text-align:right">Excellent</td></tr>
      <tr><td style="padding:5px 0;color:#6ec6f0;font-size:16px">&#9679;</td><td>700 – 749</td><td style="text-align:right">Good</td></tr>
      <tr><td style="padding:5px 0;color:#f0a500;font-size:16px">&#9679;</td><td>650 – 699</td><td style="text-align:right">Fair</td></tr>
      <tr><td style="padding:5px 0;color:#e07c52;font-size:16px">&#9679;</td><td>600 – 649</td><td style="text-align:right">Poor</td></tr>
      <tr><td style="padding:5px 0;color:#e05252;font-size:16px">&#9679;</td><td>Below 600</td><td style="text-align:right">Very Poor</td></tr>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:11px;letter-spacing:2.5px;text-transform:uppercase;color:#c9a84c;
                font-weight:600;margin-bottom:10px;padding-bottom:8px;
                border-bottom:1px solid rgba(201,168,76,0.18);margin-top:20px">
      Recent Applications
    </div>""", unsafe_allow_html=True)

    try:
        history = pd.read_sql(
            "SELECT name, dti, status, probability, timestamp FROM applicants ORDER BY id DESC LIMIT 6",
            conn
        )
        if not history.empty:
            for _, row in history.iterrows():
                col = "#2ecc8e" if row.status == "Eligible" else ("#f0a500" if row.status == "Borderline" else "#e05252")
                st.markdown(f"""
                <div style="display:flex;justify-content:space-between;align-items:center;
                            padding:10px 14px;margin:4px 0;border-radius:10px;
                            background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07)">
                  <div>
                    <div style="font-size:13px;font-weight:600">{row['name'] or 'Unknown'}</div>
                    <div style="font-size:10px;color:#a8b8d0">DTI {row['dti']:.1f}% &nbsp;·&nbsp; {str(row.timestamp)[:16]}</div>
                  </div>
                  <div style="color:{col};font-weight:700;font-size:12px">{row.status}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:12px;color:#a8b8d0;padding:8px 0">No records yet.</div>',
                        unsafe_allow_html=True)
    except Exception:
        st.markdown('<div style="font-size:12px;color:#a8b8d0">Records unavailable.</div>',
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:32px 0 12px 0;
            font-size:11px;color:rgba(168,184,208,0.4);
            border-top:1px solid rgba(201,168,76,0.1);margin-top:32px;
            letter-spacing:1.5px;text-transform:uppercase">
CreditSense &nbsp;·&nbsp; Smart Loan Intelligence &nbsp;·&nbsp; All processing is local and secure
</div>""", unsafe_allow_html=True)