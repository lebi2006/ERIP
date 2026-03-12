 # ERIP - Risk Intelligence API

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
import shap

# Create FastAPI app
app = FastAPI(
    title="Enterprise Risk Intelligence Platform",
    description="Predict and explain enterprise risk in real-time",
    version="1.0.0"
)

# Input data structure
class RiskInput(BaseModel):
    transaction_amount: float
    failed_logins: int
    vendor_payment_delay_days: int
    employee_complaints: int
    system_downtime_hours: float

# Load model once when API starts
def load_model():
    with open("models/risk_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# Welcome endpoint
@app.get("/")
def home():
    return {
        "platform": "Enterprise Risk Intelligence Platform",
        "version": "1.0.0",
        "status": "running"
    }

# Health check endpoint
@app.get("/health")
def health():
    return {"status": "healthy"}

# Risk prediction endpoint
@app.post("/predict")
def predict_risk(data: RiskInput):

    # Prepare input
    input_data = pd.DataFrame([{
        "transaction_amount": data.transaction_amount,
        "failed_logins": data.failed_logins,
        "vendor_payment_delay_days": data.vendor_payment_delay_days,
        "employee_complaints": data.employee_complaints,
        "system_downtime_hours": data.system_downtime_hours
    }])

    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    confidence = round(max(probability) * 100, 2)

    # Explain prediction
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    feature_names = [
        "transaction_amount",
        "failed_logins",
        "vendor_payment_delay_days",
        "employee_complaints",
        "system_downtime_hours"
    ]

    class_index = list(model.classes_).index(prediction)

    if isinstance(shap_values, list):
        importance = shap_values[class_index][0]
    else:
        importance = shap_values[0]

    importance_flat = np.array(importance).flatten()
    feature_importance = dict(zip(feature_names, importance_flat.tolist()))

    return {
        "risk_level": prediction,
        "confidence": confidence,
        "explanation": feature_importance,
        "input_received": data.dict()
    }