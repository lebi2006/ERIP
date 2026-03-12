 # ERIP - Risk Prediction Engine

import pandas as pd
import numpy as np
import pickle

def load_model():
    """Load our trained model"""
    with open("models/risk_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

def predict_risk(
    transaction_amount,
    failed_logins,
    vendor_payment_delay_days,
    employee_complaints,
    system_downtime_hours
):
    """Predict risk level for a single record"""
    
    # Load model
    model = load_model()
    
    # Prepare input data
    input_data = pd.DataFrame([{
        "transaction_amount": transaction_amount,
        "failed_logins": failed_logins,
        "vendor_payment_delay_days": vendor_payment_delay_days,
        "employee_complaints": employee_complaints,
        "system_downtime_hours": system_downtime_hours
    }])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    confidence = round(max(probability) * 100, 2)
    
    print(f"\n🔍 Risk Analysis Results:")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"📊 Transaction Amount:      ${transaction_amount:,.2f}")
    print(f"🔐 Failed Logins:           {failed_logins}")
    print(f"⏰ Payment Delay:           {vendor_payment_delay_days} days")
    print(f"😤 Employee Complaints:     {employee_complaints}")
    print(f"💻 System Downtime:         {system_downtime_hours} hours")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"⚠️  Risk Level:             {prediction}")
    print(f"🎯 Confidence:             {confidence}%")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    
    return prediction, confidence

if __name__ == "__main__":
    
    print("\n🧪 TEST 1 - Low Risk Scenario")
    predict_risk(
        transaction_amount=5000,
        failed_logins=1,
        vendor_payment_delay_days=2,
        employee_complaints=0,
        system_downtime_hours=0.5
    )
    
    print("\n🧪 TEST 2 - High Risk Scenario")
    predict_risk(
        transaction_amount=450000,
        failed_logins=45,
        vendor_payment_delay_days=28,
        employee_complaints=18,
        system_downtime_hours=20
    )