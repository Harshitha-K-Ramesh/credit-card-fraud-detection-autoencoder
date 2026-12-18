"""Central configuration for Credit Card Fraud Detection Using Deep Learning (Autoencoder)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RAW_CSV_PATH = RAW_DATA_DIR / "creditcard.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_autoencoder.pt"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
PIPELINE_META_PATH = MODELS_DIR / "pipeline_metadata.json"

DATASET_SUMMARY_PATH = ARTIFACTS_DIR / "dataset_summary.json"
EXPERIMENTS_PATH = ARTIFACTS_DIR / "optimization_experiments.json"
TRAINING_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
EVALUATION_RESULTS_PATH = ARTIFACTS_DIR / "evaluation_results.json"
SAMPLE_TRANSACTIONS_PATH = ARTIFACTS_DIR / "sample_transactions.json"

for _directory in (
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    ARTIFACTS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

PROJECT_INFO = {
    "app_name": "SentinelAE",
    "project_title": "Credit Card Fraud Detection Using Deep Learning",
    "subtitle": "Unsupervised Anomaly Detection with an Optimized Deep Autoencoder",
    "problem_statement": (
        "A bank wants to identify suspicious credit card transactions using historical "
        "transaction records. The system learns normal transaction patterns using an "
        "Autoencoder trained exclusively on legitimate transactions and flags anomalous "
        "transactions with elevated reconstruction errors."
    ),
    "model_type": "Deep Autoencoder (Unsupervised Anomaly Detection)",
    "dataset_name": "Credit Card Fraud Detection (ULB Machine Learning Group)",
    "dataset_reference": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    "academic_disclaimer": (
        "ACADEMIC DEMONSTRATION NOTICE: This application is an academic Deep Learning "
        "project designed for educational and research demonstration only. It is NOT a "
        "production banking security or payment fraud prevention system and must not be "
        "used to make real-world financial authorization decisions."
    ),
}

FEATURE_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
]
TARGET_COLUMN = "Class"
RANDOM_SEED = 42
