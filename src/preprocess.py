import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import yaml
import os

os.makedirs("data/prepared", exist_ok=True)

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/churn.csv")

# Encode categorical features
le_cols = ["contract", "payment_method", "internet_service", "online_security",
           "tech_support", "gender", "partner", "dependents"]
le = LabelEncoder()
for col in le_cols:
    df[col] = le.fit_transform(df[col])

train, test = train_test_split(df, test_size=params["preprocess"]["test_size"],
                                random_state=params["preprocess"]["random_state"],
                                stratify=df["churn"])

train.to_csv("data/prepared/train.csv", index=False)
test.to_csv("data/prepared/test.csv", index=False)
print(f"Train: {len(train)} rows, Test: {len(test)} rows")
print(f"Train churn rate: {train['churn'].mean():.1%}")
