import os
from pathlib import Path

MODEL_NAME = "heart-disease-classifier"
EXPERIMENT_NAME = "heart-disease-drift"
P_VALUE_THRESHOLD = 0.05
TARGET_COLUMN = "HeartDisease"
TRAIN_DATASET_NAME = "heart.csv"
DRIFT_DATASET_NAME = "heart_test.csv"
DRIFT_DETECTOR_PATH = "/tmp/drift_detector.pkl"


def _default_drift_database_url() -> str:
    host = "host.docker.internal" if Path("/.dockerenv").exists() else "localhost"
    return f"postgresql+psycopg2://postgres:yourpassword@{host}:5432/heart_disease_db"


def _resolve_data_dir() -> Path:
    candidate_dirs = [
        Path("/opt/airflow/data/raw"),
        Path(__file__).resolve().parents[2] / "data" / "raw",
    ]
    for candidate in candidate_dirs:
        if candidate.exists():
            return candidate
    return candidate_dirs[-1]


RAW_DATA_DIR = _resolve_data_dir()
DATA_ROOT_DIR = RAW_DATA_DIR.parent
TRAIN_DATA_PATH = RAW_DATA_DIR / TRAIN_DATASET_NAME
DRIFT_DATA_PATH = RAW_DATA_DIR / DRIFT_DATASET_NAME
DVC_REPO_DIR = Path(os.getenv("DVC_REPO_DIR", DATA_ROOT_DIR))
SNAPSHOTS_DIR = Path(os.getenv("DVC_SNAPSHOTS_DIR", DVC_REPO_DIR / "snapshots"))
DRIFT_DATABASE_URL = os.getenv("DRIFT_DATABASE_URL", _default_drift_database_url())
INFERENCE_TABLE_NAME = os.getenv("DRIFT_INFERENCE_TABLE", "prediction_logs")
REFERENCE_TABLE_NAME = os.getenv("DRIFT_REFERENCE_TABLE", "prediction_logs_history")