 
# ERIP - Explainable AI Layer

import pandas as pd
import numpy as np
import pickle
import shap

def load_model():
    """Load our trained model"""
    with open("models/risk_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

def explain_prediction(
    transaction_amount,
    failed_logins,
    vendor_payment_delay_days,
    employee_complaints,
    system_downtime_hours
):
    """Predict risk AND explain why"""

    # Load model
    model = load_model()

    # Prepare input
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

    # Explain prediction using SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    # Get feature importance for this prediction
    feature_names = [
        "transaction_amount",
        "failed_logins",
        "vendor_payment_delay_days",
        "employee_complaints",
        "system_downtime_hours"
    ]

    # Find which class was predicted
    class_index = list(model.classes_).index(prediction)
    
    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        importance = shap_values[class_index][0]
    else:
        importance = shap_values[0]

    # pair feature names with importance scores
    importance_flat = np.array(importance).flatten()
    feature_importance = dict(zip(feature_names, importance_flat))
    sorted_features = sorted(
        feature_importance.items(),
        key=lambda x: float(abs(x[1])),
        reverse=True
    )

    # Print results
    print(f"\n🔍 Risk Analysis with Explanation:")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"⚠️  Risk Level:    {prediction}")
    print(f"🎯 Confidence:    {confidence}%")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"📋 Why this risk level?")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    for feature, importance_score in sorted_features:
        bar = "█" * int(abs(importance_score) * 20)
        direction = "⬆️ increases" if importance_score > 0 else "⬇️ decreases"
        print(f"  {feature:<35} {direction} risk  {bar}")

    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    return prediction, confidence, sorted_features

if __name__ == "__main__":

    print("\n🧪 TEST 1 - Low Risk Scenario")
    explain_prediction(
        transaction_amount=5000,
        failed_logins=1,
        vendor_payment_delay_days=2,
        employee_complaints=0,
        system_downtime_hours=0.5
    )

    print("\n🧪 TEST 2 - Critical Risk Scenario")
    explain_prediction(
        transaction_amount=450000,
        failed_logins=45,
        vendor_payment_delay_days=28,
        employee_complaints=18,
        system_downtime_hours=20
    )