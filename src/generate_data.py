import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000

data = {
    "tenure": np.random.randint(1, 72, n),
    "monthly_charges": np.round(np.random.uniform(18, 118, n), 2),
    "total_charges": np.zeros(n),
    "contract": np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.25, 0.25]),
    "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
    "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20]),
    "online_security": np.random.choice(["Yes", "No", "No internet"], n),
    "tech_support": np.random.choice(["Yes", "No", "No internet"], n),
    "gender": np.random.choice(["Male", "Female"], n),
    "senior_citizen": np.random.choice([0, 1], n, p=[0.84, 0.16]),
    "partner": np.random.choice(["Yes", "No"], n),
    "dependents": np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
}

df = pd.DataFrame(data)
df["total_charges"] = np.round(df["tenure"] * df["monthly_charges"] * np.random.uniform(0.8, 1.1, n), 2)

# Generate realistic churn based on features
churn_prob = np.zeros(n)
churn_prob += (df["contract"] == "Month-to-month").astype(float) * 0.3
churn_prob += (df["internet_service"] == "Fiber optic").astype(float) * 0.15
churn_prob += (df["payment_method"] == "Electronic check").astype(float) * 0.1
churn_prob += (df["online_security"] == "No").astype(float) * 0.1
churn_prob += (df["tech_support"] == "No").astype(float) * 0.1
churn_prob += (df["tenure"] < 12).astype(float) * 0.15
churn_prob += (df["monthly_charges"] > 70).astype(float) * 0.1
churn_prob = np.clip(churn_prob, 0.05, 0.85)

df["churn"] = (np.random.random(n) < churn_prob).astype(int)

df.to_csv("data/churn.csv", index=False)
print(f"Dataset created: {len(df)} rows")
print(f"Churn rate: {df['churn'].mean():.1%}")
print(f"Features: {list(df.columns)}")
