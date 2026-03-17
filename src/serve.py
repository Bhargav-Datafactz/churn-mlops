from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)
print("Model loaded!")

app = FastAPI(title="Churn Prediction API", version="1.0")

class CustomerInput(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract: int
    payment_method: int
    internet_service: int
    online_security: int
    tech_support: int
    gender: int
    senior_citizen: int
    partner: int
    dependents: int

class PredictionOutput(BaseModel):
    churn: int
    churn_probability: float
    risk_level: str

@app.get("/")
def root():
    return {"status": "running", "model": "churn-classifier", "version": "v1"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    features = np.array([[customer.tenure, customer.monthly_charges, customer.total_charges,
                          customer.contract, customer.payment_method, customer.internet_service,
                          customer.online_security, customer.tech_support, customer.gender,
                          customer.senior_citizen, customer.partner, customer.dependents]])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]
    risk = "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low"
    return PredictionOutput(churn=int(prediction), churn_probability=round(float(probability), 4), risk_level=risk)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
