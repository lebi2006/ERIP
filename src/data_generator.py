# ERIP - Improved Synthetic Enterprise Data Generator

import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_enterprise_data(num_records=1000):
    """Generate realistic enterprise risk data with real patterns"""

    departments = ["Finance", "IT", "HR", "Operations", "Supply Chain"]

    # Generate base features
    failed_logins = np.random.randint(0, 50, num_records)
    vendor_payment_delay = np.random.randint(0, 30, num_records)
    employee_complaints = np.random.randint(0, 20, num_records)
    system_downtime = np.random.uniform(0, 24, num_records).round(2)
    transaction_amount = np.random.uniform(1000, 500000, num_records).round(2)

    # Calculate realistic risk score based on actual patterns
    risk_score = (
        (failed_logins / 50) * 30 +
        (vendor_payment_delay / 30) * 25 +
        (employee_complaints / 20) * 25 +
        (system_downtime / 24) * 20
    ).round(2)

    # Scale to 1-100
    risk_score = (risk_score * 100 / risk_score.max()).clip(1, 100).round(0).astype(int)

    data = {
        "record_id": range(1, num_records + 1),
        "department": np.random.choice(departments, num_records),
        "transaction_amount": transaction_amount,
        "failed_logins": failed_logins,
        "vendor_payment_delay_days": vendor_payment_delay,
        "employee_complaints": employee_complaints,
        "system_downtime_hours": system_downtime,
        "risk_score": risk_score
    }

    df = pd.DataFrame(data)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/enterprise_data.csv", index=False)

    print(f"✅ Generated {num_records} realistic records!")
    print(f"✅ Saved to data/enterprise_data.csv")
    print(f"\nRisk Score Distribution:")
    print(f"  LOW (1-25):      {len(df[df.risk_score <= 25])} records")
    print(f"  MEDIUM (26-50):  {len(df[(df.risk_score > 25) & (df.risk_score <= 50)])} records")
    print(f"  HIGH (51-75):    {len(df[(df.risk_score > 50) & (df.risk_score <= 75)])} records")
    print(f"  CRITICAL (76+):  {len(df[df.risk_score > 75])} records")

    return df

if __name__ == "__main__":
    generate_enterprise_data()