import os
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent

# Data paths
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_churn.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_churn.csv"

# Model paths
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"

# Random seeds for reproducibility
RANDOM_SEED = 42

# Risk Thresholds
RISK_THRESHOLD_LOW = 0.3
RISK_THRESHOLD_HIGH = 0.7

# Model hyperparameters (placeholder)
TEST_SIZE = 0.2

# Categorical and Numeric column mappings
TARGET_COL = "Churn"
ID_COL = "customerID"
