"""
Shared heart disease preprocessing utilities for training and drift detection.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "HeartDisease"
RAW_FEATURE_COLUMNS = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]
CANONICAL_COLUMN_NAMES = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CATEGORICAL_FEATURES = ["ChestPainType", "RestingECG", "ST_Slope"]
BINARY_ENCODINGS = {
    "Sex": {"M": 1, "F": 0},
    "ExerciseAngina": {"Y": 1, "N": 0},
}
COLUMN_ALIASES = {
    "age": "Age",
    "sex": "Sex",
    "chestpaintype": "ChestPainType",
    "restingbp": "RestingBP",
    "cholesterol": "Cholesterol",
    "fastingbs": "FastingBS",
    "restingecg": "RestingECG",
    "maxhr": "MaxHR",
    "exerciseangina": "ExerciseAngina",
    "oldpeak": "Oldpeak",
    "stslope": "ST_Slope",
    "heartdisease": "HeartDisease",
}
DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "heart.csv"


def load_heart_data(path: Path | None = None) -> pd.DataFrame:
    dataset_path = path or DATASET_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    data = pd.read_csv(dataset_path)
    print(f"Dataset loaded: {data.shape[0]} rows, {data.shape[1]} columns")
    return data


def _normalize_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    normalized = dataframe.copy()
    rename_map = {}
    for column_name in normalized.columns:
        compact_name = "".join(character for character in column_name.strip().lower() if character.isalnum())
        rename_map[column_name] = COLUMN_ALIASES.get(compact_name, column_name.strip())
    normalized = normalized.rename(columns=rename_map)
    return normalized


def _validate_columns(dataframe: pd.DataFrame, require_target: bool) -> None:
    required_columns = list(RAW_FEATURE_COLUMNS)
    if require_target:
        required_columns.append(TARGET_COLUMN)

    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def encode_heart_dataframe(dataframe: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    encoded = _normalize_columns(dataframe)
    _validate_columns(encoded, require_target=require_target)

    for column_name, mapping in BINARY_ENCODINGS.items():
        if column_name in encoded.columns:
            encoded[column_name] = encoded[column_name].replace(mapping)

    categorical_to_encode = [
        column_name
        for column_name in CATEGORICAL_FEATURES
        if column_name in encoded.columns and encoded[column_name].dtype == "object"
    ]
    if categorical_to_encode:
        encoded = pd.get_dummies(encoded, columns=categorical_to_encode, drop_first=True)

    return encoded


def fit_feature_preprocessor(reference_features: pd.DataFrame):
    prepared = reference_features.copy()
    prepared = prepared.reindex(sorted(prepared.columns), axis=1)

    imputer = None
    if "Cholesterol" in prepared.columns:
        prepared["Cholesterol"] = prepared["Cholesterol"].replace(0, np.nan)
        imputer = SimpleImputer(strategy="median")
        prepared[["Cholesterol"]] = imputer.fit_transform(prepared[["Cholesterol"]])

    numeric_columns = [column for column in NUMERIC_FEATURES if column in prepared.columns]
    scaler = None
    if numeric_columns:
        scaler = StandardScaler()
        prepared[numeric_columns] = scaler.fit_transform(prepared[numeric_columns])

    preprocessor = {
        "reference_columns": list(prepared.columns),
        "numeric_columns": numeric_columns,
        "imputer": imputer,
        "scaler": scaler,
    }
    return prepared, preprocessor


def transform_with_preprocessor(features: pd.DataFrame, preprocessor: dict) -> pd.DataFrame:
    transformed = features.copy()
    transformed = transformed.reindex(columns=preprocessor["reference_columns"], fill_value=0.0)

    if "Cholesterol" in transformed.columns and preprocessor["imputer"] is not None:
        transformed["Cholesterol"] = transformed["Cholesterol"].replace(0, np.nan)
        transformed[["Cholesterol"]] = preprocessor["imputer"].transform(transformed[["Cholesterol"]])

    if preprocessor["numeric_columns"] and preprocessor["scaler"] is not None:
        transformed[preprocessor["numeric_columns"]] = preprocessor["scaler"].transform(
            transformed[preprocessor["numeric_columns"]]
        )

    return transformed


def prepare_reference_features(dataframe: pd.DataFrame | None = None):
    raw_data = load_heart_data() if dataframe is None else dataframe.copy()
    encoded = encode_heart_dataframe(raw_data, require_target=True)

    features = encoded.drop(columns=[TARGET_COLUMN])
    target = encoded[TARGET_COLUMN].to_numpy()
    prepared_features, preprocessor = fit_feature_preprocessor(features)
    return prepared_features, target, preprocessor


def transform_inference_dataframe(dataframe: pd.DataFrame, preprocessor: dict):
    encoded = encode_heart_dataframe(dataframe, require_target=False)
    if TARGET_COLUMN in encoded.columns:
        encoded = encoded.drop(columns=[TARGET_COLUMN])
    return transform_with_preprocessor(encoded, preprocessor)


def preprocess_heart_data(test_size=0.2, random_state=42):
    encoded = encode_heart_dataframe(load_heart_data(), require_target=True)

    X = encoded.drop(columns=[TARGET_COLUMN])
    y = encoded[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    X_train_prepared, preprocessor = fit_feature_preprocessor(X_train)
    X_test_prepared = transform_with_preprocessor(X_test, preprocessor)

    print("Preprocessing complete:")
    print(f"  Training set: {X_train_prepared.shape}")
    print(f"  Test set: {X_test_prepared.shape}")
    print(f"  Features: {list(X_train_prepared.columns)}")

    return (
        X_train_prepared,
        X_test_prepared,
        y_train,
        y_test,
        preprocessor["scaler"],
        preprocessor["reference_columns"],
    )


def preprocess_for_serialization(test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_heart_data(
        test_size=test_size,
        random_state=random_state,
    )

    return {
        "X_train": X_train.values.tolist(),
        "y_train": y_train.values.tolist(),
        "X_test": X_test.values.tolist(),
        "y_test": y_test.values.tolist(),
        "feature_names": feature_names,
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
    }