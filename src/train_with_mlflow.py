 # ERIP - Model Training with MLflow Experiment Tracking

import pandas as pd
import numpy as np
import pickle
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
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

def train_with_tracking(n_estimators=100, max_depth=None):
    """Train model and track everything with MLflow"""

    # Set experiment name
    mlflow.set_experiment("ERIP_Risk_Classification")

    with mlflow.start_run():

        # Step 1 - Load data
        print("📂 Loading enterprise data...")
        df = pd.read_csv("data/enterprise_data.csv")
        df["risk_label"] = df["risk_score"].apply(assign_risk_label)

        # Step 2 - Prepare features
        features = [
            "transaction_amount",
            "failed_logins",
            "vendor_payment_delay_days",
            "employee_complaints",
            "system_downtime_hours"
        ]

        X = df[features]
        y = df["risk_label"]

        # Step 3 - Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Step 4 - Log parameters
        print("📝 Logging parameters...")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))

        # Step 5 - Train model
        print("🤖 Training model...")
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Step 6 - Evaluate
        print("📊 Evaluating model...")
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        # Step 7 - Log metrics
        print("📈 Logging metrics...")
        mlflow.log_metric("accuracy", round(accuracy, 4))
        mlflow.log_metric("f1_score", round(f1, 4))

        # Step 8 - Save and log model
        print("💾 Saving model...")
        os.makedirs("models", exist_ok=True)
        with open("models/risk_model.pkl", "wb") as f:
            pickle.dump(model, f)

        mlflow.sklearn.log_model(model, "risk_model")

        print(f"\n✅ Experiment Complete!")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"📊 Accuracy:     {round(accuracy * 100, 2)}%")
        print(f"📊 F1 Score:     {round(f1, 4)}")
        print(f"⚙️  Estimators:  {n_estimators}")
        print(f"⚙️  Max Depth:   {max_depth}")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

        return accuracy, f1

if __name__ == "__main__":

    print("🧪 Experiment 1 — Default settings")
    train_with_tracking(n_estimators=100, max_depth=None)

    print("\n🧪 Experiment 2 — More trees")
    train_with_tracking(n_estimators=200, max_depth=None)

    print("\n🧪 Experiment 3 — Limited depth")
    train_with_tracking(n_estimators=100, max_depth=5)