from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "credit_card_default.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_FILENAME = "credit_risk_model.joblib"
MODEL_PATH = MODEL_DIR / MODEL_FILENAME

RANDOM_STATE = 42

TARGET = "default"
PAY_STATUS = [f"PAY_{month}" for month in range(1, 7)]
BILL_AMOUNTS = [f"BILL_AMT{month}" for month in range(1, 7)]
PAY_AMOUNTS = [f"PAY_AMT{month}" for month in range(1, 7)]
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]
FEATURES = ["LIMIT_BAL", *CATEGORICAL_FEATURES, "AGE", *PAY_STATUS, *BILL_AMOUNTS, *PAY_AMOUNTS]
