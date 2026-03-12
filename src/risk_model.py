# ERIP - Risk Classification Model

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
import os

def assign_risk_label(score):
    """Convert risk score to risk level"""
    if score <= 25:
        return "LOW"
    elif score <= 50:
        return "MEDIUM"
    elif score <= 75:
        return "HIGH"
    else:
        return "CRITICAL"

def train_risk_model():
    """Train our risk classification model"""
    
    # Step 1 - Load data
    print("📂 Loading enterprise data...")
    df = pd.read_csv("data/enterprise_data.csv")
    
    # Step 2 - Create risk labels
    print("🏷️  Creating risk labels...")
    df["risk_label"] = df["risk_score"].apply(assign_risk_label)
    
    # Step 3 - Prepare features
    features = [
        "transaction_amount",
        "failed_logins", 
        "vendor_payment_delay_days",
        "employee_complaints",
        "system_downtime_hours"
    ]
    
    X = df[features]
    y = df["risk_label"]
    
    # Step 4 - Split data
    print("✂️  Splitting data into train and test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Step 5 - Train model
    print("🤖 Training Risk Classification Model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Step 6 - Evaluate model
    print("\n📊 Model Performance:")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # Step 7 - Save model
    os.makedirs("models", exist_ok=True)
    with open("models/risk_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("✅ Model saved to models/risk_model.pkl")
    
    return model

if __name__ == "__main__":
    train_risk_model()