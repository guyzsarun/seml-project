"""
Heart Disease Data Preprocessing Module
Handles data loading, encoding, scaling, and train-test split
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import pickle
import base64


# Path to heart disease dataset
DATASET_PATH = Path(__file__).parent.parent.parent.parent / "data" / "raw" / "heart.csv"


def load_heart_data():
    """
    Load the heart disease dataset from CSV file.

    Returns:
        pd.DataFrame: Raw heart disease data
    """
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found at: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded: {data.shape[0]} rows, {data.shape[1]} columns")
    return data


def preprocess_heart_data(test_size=0.2, random_state=42):
    """
    Complete preprocessing pipeline for heart disease data.

    This follows the exact preprocessing steps from the notebook:
    1. Binary encoding for Sex and ExerciseAngina
    2. One-hot encoding for categorical features
    3. Handle missing Cholesterol values (zeros replaced with median)
    4. Feature scaling using StandardScaler
    5. Train-test split

    Args:
        test_size (float): Proportion of dataset for testing (default: 0.2)
        random_state (int): Random seed for reproducibility (default: 42)

    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    # 1. Load data
    data = load_heart_data()

    # 2. Identify feature groups
    numeric_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

    # 3. Binary Encoding (explicit mapping)
    if 'Sex' in data.columns:
        data['Sex'] = data['Sex'].map({'M': 1, 'F': 0})

    if 'ExerciseAngina' in data.columns:
        data['ExerciseAngina'] = data['ExerciseAngina'].map({'Y': 1, 'N': 0})

    # 4. One-Hot Encoding for remaining categorical variables
    categorical_to_encode = [col for col in categorical_features
                            if col in data.columns and data[col].dtype == 'object']
    data = pd.get_dummies(data, columns=categorical_to_encode, drop_first=True)

    # 5. Clean column names
    data.columns = data.columns.str.strip()

    # 6. Separate features and target
    X = data.drop('HeartDisease', axis=1)
    y = data['HeartDisease']

    # 7. Train-Test Split (BEFORE scaling to prevent data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 8. Handle Cholesterol zeros (replace with NaN, then impute with median)
    X_train['Cholesterol'] = X_train['Cholesterol'].replace(0, np.nan)
    X_test['Cholesterol'] = X_test['Cholesterol'].replace(0, np.nan)

    imputer = SimpleImputer(strategy='median')
    X_train[['Cholesterol']] = imputer.fit_transform(X_train[['Cholesterol']])
    X_test[['Cholesterol']] = imputer.transform(X_test[['Cholesterol']])

    # 9. Feature Scaling (StandardScaler)
    scaler = StandardScaler()
    features_to_scale = [col for col in numeric_features if col in X_train.columns]

    X_train[features_to_scale] = scaler.fit_transform(X_train[features_to_scale])
    X_test[features_to_scale] = scaler.transform(X_test[features_to_scale])

    print(f"Preprocessing complete:")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Features: {list(X_train.columns)}")

    return X_train, X_test, y_train, y_test, scaler, list(X_train.columns)


def preprocess_for_serialization(test_size=0.2, random_state=42):
    """
    Preprocess data and return in serializable format for Airflow task passing.

    Includes scaler and imputer as base64-encoded pickled objects for later use
    on real data (prevents data leakage).

    Returns:
        dict: Dictionary containing train/test data, feature names, and transformers
    """
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_heart_data(
        test_size=test_size,
        random_state=random_state
    )

    # Create imputer for Cholesterol (for consistency with preprocessing)
    imputer = SimpleImputer(strategy='median')
    # Fit on training data
    X_train_for_impute = X_train[['Cholesterol']].copy()
    X_train_for_impute = X_train_for_impute.replace(0, np.nan)
    imputer.fit(X_train_for_impute)

    # Serialize transformers as base64-encoded pickle objects
    scaler_bytes = pickle.dumps(scaler)
    scaler_b64 = base64.b64encode(scaler_bytes).decode('utf-8')

    imputer_bytes = pickle.dumps(imputer)
    imputer_b64 = base64.b64encode(imputer_bytes).decode('utf-8')

    return {
        'X_train': X_train.values.tolist(),
        'y_train': y_train.values.tolist(),
        'X_test': X_test.values.tolist(),
        'y_test': y_test.values.tolist(),
        'feature_names': feature_names,
        'train_shape': X_train.shape,
        'test_shape': X_test.shape,
        'scaler_b64': scaler_b64,  # Base64-encoded scaler
        'imputer_b64': imputer_b64  # Base64-encoded imputer
    }


def deserialize_transformer(transformer_b64):
    """
    Deserialize a base64-encoded pickled transformer object.

    Args:
        transformer_b64 (str): Base64-encoded pickled transformer

    Returns:
        Deserialized transformer (scaler, imputer, etc.)
    """
    transformer_bytes = base64.b64decode(transformer_b64.encode('utf-8'))
    return pickle.loads(transformer_bytes)


def get_scaler_and_imputer(data):
    """
    Extract and deserialize scaler and imputer from preprocessed data dict.

    Args:
        data (dict): Preprocessed data dictionary from preprocess_for_serialization

    Returns:
        tuple: (scaler, imputer)
    """
    scaler = deserialize_transformer(data['scaler_b64'])
    imputer = deserialize_transformer(data['imputer_b64'])
    return scaler, imputer