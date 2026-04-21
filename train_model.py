import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

np.random.seed(42)

data = []

# Generate synthetic dataset
for _ in range(300):
    income = np.random.randint(20000, 100000)
    credit_score = np.random.randint(500, 850)
    loan_amount = np.random.randint(50000, 500000)
    emi = np.random.randint(5000, 30000)

    dti = (emi / income) * 100

    # Only for training dataset creation
    if credit_score > 720 and dti < 40:
        status = "Eligible"
    elif credit_score > 600 and dti < 55:
        status = "Borderline"
    else:
        status = "Rejected"

    data.append([income, credit_score, loan_amount, emi, dti, status])

df = pd.DataFrame(data, columns=[
    "income", "credit_score", "loan_amount", "emi", "dti", "status"
])

X = df[["income", "credit_score", "loan_amount", "emi", "dti"]]

le = LabelEncoder()
y = le.fit_transform(df["status"])

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

joblib.dump(model, "loan_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model trained successfully!")