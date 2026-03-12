# ERIP - Enterprise Risk Intelligence Platform
# Configuration File

PROJECT_NAME = "Enterprise Risk Intelligence Platform"
VERSION = "1.0.0"

# Folders
DATA_DIR = "data/"
MODELS_DIR = "models/"
LOGS_DIR = "logs/"

# Risk Settings
RISK_LEVELS = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4
}

print(f"✅ {PROJECT_NAME} v{VERSION} config loaded!")