import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import pickle
import os

def train_anomaly_detector():
    """Train anomaly detection model"""

    print("📂 Loading enterprise data...")
    df = pd.read_csv("data/enterprise_data.csv")

    features = [
        "transaction_amount",
        "failed_logins",
        "vendor_payment_delay_days",
        "employee_complaints",
        "system_downtime_hours"
    ]

    X = df[features].values

    # Scale the data first
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    print("🤖 Training Anomaly Detector...")
    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )
    model.fit(X_scaled)

    # Save both model and scaler
    os.makedirs("models", exist_ok=True)
    with open("models/anomaly_detector.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("models/anomaly_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("✅ Anomaly Detector saved!")
    return model, scaler

def detect_anomaly(
    transaction_amount,
    failed_logins,
    vendor_payment_delay_days,
    employee_complaints,
    system_downtime_hours
):
    """Detect if new data is anomalous"""

    # Load model and scaler
    with open("models/anomaly_detector.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/anomaly_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Prepare and scale input
    input_array = np.array([[
        transaction_amount,
        failed_logins,
        vendor_payment_delay_days,
        employee_complaints,
        system_downtime_hours
    ]])

    input_scaled = scaler.transform(input_array)

    # Predict
    prediction = model.predict(input_scaled)[0]
    score = model.decision_function(input_scaled)[0]

    # -1 = anomaly, 1 = normal in sklearn
    is_anomaly = prediction == -1
    status = "🚨 ANOMALY DETECTED" if is_anomaly else "✅ NORMAL"

    print(f"\n🔍 Anomaly Detection Results:")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"Status:          {status}")
    print(f"Anomaly Score:   {round(score, 4)}")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    return is_anomaly, score

if __name__ == "__main__":

    # Train the model first
    train_anomaly_detector()

    print("\n🧪 TEST 1 - Normal Activity")
    detect_anomaly(
        transaction_amount=50000,
        failed_logins=5,
        vendor_payment_delay_days=5,
        employee_complaints=3,
        system_downtime_hours=2.0
    )

    print("\n🧪 TEST 2 - Suspicious Activity")
    detect_anomaly(
        transaction_amount=499000,
        failed_logins=49,
        vendor_payment_delay_days=29,
        employee_complaints=19,
        system_downtime_hours=23
    )

    print("\n🧪 TEST 3 - Unusual Transaction")
    detect_anomaly(
        transaction_amount=499000,
        failed_logins=0,
        vendor_payment_delay_days=0,
        employee_complaints=0,
        system_downtime_hours=0
    )