from pathlib import Path

import pandas as pd

from config import DRIFT_DATA_PATH, TARGET_COLUMN, TRAIN_DATA_PATH


def _load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def _split_features_and_target(df: pd.DataFrame):
    features = df.drop(columns=[TARGET_COLUMN])
    target = df[TARGET_COLUMN].to_numpy()
    return features, target


def _encode_with_reference(reference_features: pd.DataFrame, incoming_features: pd.DataFrame | None = None):
    reference_encoded = pd.get_dummies(reference_features, dtype=float)
    if incoming_features is None:
        return reference_encoded.to_numpy(dtype=float)

    incoming_encoded = pd.get_dummies(incoming_features, dtype=float)
    incoming_aligned = incoming_encoded.reindex(columns=reference_encoded.columns, fill_value=0.0)
    return incoming_aligned.to_numpy(dtype=float)


def generate_initial_data():
    train_df = _load_dataset(TRAIN_DATA_PATH)
    train_features, y_train = _split_features_and_target(train_df)
    X_train = _encode_with_reference(train_features)
    return X_train, y_train


def generate_drifted_data():
    train_df = _load_dataset(TRAIN_DATA_PATH)
    drift_df = _load_dataset(DRIFT_DATA_PATH)

    train_features, _ = _split_features_and_target(train_df)
    drift_features, y_drift = _split_features_and_target(drift_df)
    X_drift = _encode_with_reference(train_features, drift_features)
    return X_drift, y_drift