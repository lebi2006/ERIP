 # ⚠️ Enterprise Risk Intelligence Platform (ERIP)
> "Predict risk before it becomes a crisis."

## 🌟 Overview
ERIP is a production-grade AI platform that ingests enterprise data,
detects anomalies, predicts risk levels, and explains every prediction
in plain English — in real time.

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| 🤖 ML Risk Classification | Predicts LOW / MEDIUM / HIGH / CRITICAL risk |
| 🧠 Explainable AI | SHAP-powered explanations for every prediction |
| 🚨 Anomaly Detection | Flags unusual patterns before they become crises |
| 📊 Interactive Dashboard | Real-time Streamlit visualization |
| 🔌 REST API | FastAPI endpoints for enterprise integration |
| 📈 MLflow Tracking | Full experiment tracking and model versioning |
| 🐳 Docker | Fully containerized for any environment |

---

## 🏗️ System Architecture
```
Enterprise Data
      ↓
Data Pipeline (Pandas)
      ↓
Feature Engineering
      ↓
┌─────────────────────┐
│   ML Models         │
│  - Risk Classifier  │
│  - Anomaly Detector │
└─────────────────────┘
      ↓
Explainable AI (SHAP)
      ↓
FastAPI REST API
      ↓
Streamlit Dashboard
```

---

## 🛠️ Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10 |
| ML Models | scikit-learn, RandomForest |
| Explainability | SHAP |
| Anomaly Detection | Isolation Forest |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Experiment Tracking | MLflow |
| Containerization | Docker |

---

## 📁 Project Structure
```
ERIP/
├── src/
│   ├── api.py                 # FastAPI REST API
│   ├── dashboard.py           # Streamlit Dashboard
│   ├── risk_model.py          # ML Risk Classifier
│   ├── anomaly_detector.py    # Anomaly Detection
│   ├── explainer.py           # SHAP Explainability
│   ├── train_with_mlflow.py   # MLflow Experiment Tracking
│   └── data_generator.py      # Synthetic Data Pipeline
├── data/
│   └── enterprise_data.csv    # Generated Enterprise Data
├── models/
│   ├── risk_model.pkl         # Trained Risk Model
│   └── anomaly_detector.pkl   # Trained Anomaly Model
├── configs/
│   └── config.py              # Platform Configuration
├── Dockerfile                 # Docker Configuration
├── requirements.txt           # Python Dependencies
└── README.md                  # This file
```

---

## 🚀 Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/yourusername/ERIP.git
cd ERIP
conda create -n erip_env python=3.10.11 -y
conda activate erip_env
pip install -r requirements.txt
```

### 2. Generate Data & Train Models
```bash
python src/data_generator.py
python src/risk_model.py
python src/anomaly_detector.py
```

### 3. Run the API
```bash
uvicorn src.api:app --reload
```

### 4. Run the Dashboard
```bash
streamlit run src/dashboard.py
```

### 5. Run with Docker
```bash
docker build -t erip-platform .
docker run -p 8000:8000 erip-platform
```

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 83% |
| F1 Score | 0.81 |
| Risk Levels | 4 (LOW/MEDIUM/HIGH/CRITICAL) |
| Training Records | 800 |
| Test Records | 200 |

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Platform status |
| `/health` | GET | Health check |
| `/predict` | POST | Risk prediction + explanation |

### Example API Request
```json
{
  "transaction_amount": 450000,
  "failed_logins": 45,
  "vendor_payment_delay_days": 28,
  "employee_complaints": 18,
  "system_downtime_hours": 20
}
```

### Example API Response
```json
{
  "risk_level": "CRITICAL",
  "confidence": 92.0,
  "explanation": {
    "system_downtime_hours": 0.22,
    "employee_complaints": 0.003,
    "transaction_amount": -0.002
  }
}
```

---

## 👨‍💻 Author
Built as a portfolio project demonstrating:
- Production ML Engineering
- MLOps best practices
- Enterprise system design
- Explainable AI
- Real-time risk intelligence