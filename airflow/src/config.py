from pathlib import Path

MODEL_NAME = "heart-disease-classifier"
EXPERIMENT_NAME = "heart-disease-drift"
P_VALUE_THRESHOLD = 0.05
TARGET_COLUMN = "HeartDisease"
TRAIN_DATASET_NAME = "heart.csv"
DRIFT_DATASET_NAME = "heart_test.csv"
DRIFT_DETECTOR_PATH = "/tmp/drift_detector.pkl"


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
TRAIN_DATA_PATH = RAW_DATA_DIR / TRAIN_DATASET_NAME
DRIFT_DATA_PATH = RAW_DATA_DIR / DRIFT_DATASET_NAME