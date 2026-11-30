from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "01_raw"
PROCESSED_DATA_DIR = DATA_DIR / "03_processed"

RAW_DATA_FILE = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TRAIN_FILE = PROCESSED_DATA_DIR / "eda_df.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test_df.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "churn_logreg.joblib"

NEW_CUSTOMERS_FILE = RAW_DATA_DIR / "new_customers.csv"
PREDICTIONS_DIR = DATA_DIR / "04_predictions"
PREDICTIONS_FILE = PREDICTIONS_DIR / "predictions.csv"

CONFIG_FILE = PROJECT_ROOT / "config" / "model.toml"
