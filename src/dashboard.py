 
# ERIP - Risk Intelligence Dashboard

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import shap

# Page configuration
st.set_page_config(
    page_title="Enterprise Risk Intelligence Platform",
    page_icon="⚠️",
    layout="wide"
)

# Load model
def load_model():
    with open("models/risk_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# Title
st.title("⚠️ Enterprise Risk Intelligence Platform")
st.markdown("### Real-time Risk Prediction & Explanation Dashboard")
st.divider()

# Sidebar inputs
st.sidebar.title("📊 Enter Company Data")
st.sidebar.markdown("Adjust the values to predict risk level")

transaction_amount = st.sidebar.slider(
    "Transaction Amount ($)",
    min_value=1000,
    max_value=500000,
    value=50000,
    step=1000
)

failed_logins = st.sidebar.slider(
    "Failed Login Attempts",
    min_value=0,
    max_value=50,
    value=5
)

payment_delay = st.sidebar.slider(
    "Vendor Payment Delay (days)",
    min_value=0,
    max_value=30,
    value=5
)

employee_complaints = st.sidebar.slider(
    "Employee Complaints",
    min_value=0,
    max_value=20,
    value=2
)

system_downtime = st.sidebar.slider(
    "System Downtime (hours)",
    min_value=0.0,
    max_value=24.0,
    value=1.0,
    step=0.5
)

# Predict button
if st.sidebar.button("🔍 Analyze Risk", use_container_width=True):

    # Prepare input
    input_data = pd.DataFrame([{
        "transaction_amount": transaction_amount,
        "failed_logins": failed_logins,
        "vendor_payment_delay_days": payment_delay,
        "employee_complaints": employee_complaints,
        "system_downtime_hours": system_downtime
    }])

    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    confidence = round(max(probability) * 100, 2)

    # Risk color
    risk_colors = {
        "LOW": "🟢",
        "MEDIUM": "🟡",
        "HIGH": "🟠",
        "CRITICAL": "🔴"
    }

    # Top row metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Risk Level",
            value=f"{risk_colors[prediction]} {prediction}"
        )

    with col2:
        st.metric(
            label="Confidence",
            value=f"{confidence}%"
        )

    with col3:
        st.metric(
            label="Transaction Amount",
            value=f"${transaction_amount:,}"
        )

    st.divider()

    # Explanation
    st.markdown("### 📋 Why this risk level?")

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

    # Bar chart
    fig = px.bar(
        x=list(feature_importance.keys()),
        y=list(feature_importance.values()),
        color=list(feature_importance.values()),
        color_continuous_scale=["green", "yellow", "red"],
        title="Feature Importance — What's driving the risk?",
        labels={"x": "Factor", "y": "Impact on Risk"}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Probability breakdown
    st.markdown("### 🎯 Risk Level Probabilities")

    prob_df = pd.DataFrame({
        "Risk Level": model.classes_,
        "Probability": (probability * 100).round(2)
    })

    fig2 = px.pie(
        prob_df,
        values="Probability",
        names="Risk Level",
        color="Risk Level",
        color_discrete_map={
            "LOW": "green",
            "MEDIUM": "yellow",
            "HIGH": "orange",
            "CRITICAL": "red"
        },
        title="Probability Distribution Across Risk Levels"
    )
    st.plotly_chart(fig2, use_container_width=True)

else:
    st.info("👈 Adjust the values in the sidebar and click 'Analyze Risk' to see predictions!")