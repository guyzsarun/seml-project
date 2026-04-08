"""
Simple script to load model and preprocessing artifacts from pkl files
"""

import pickle
import json
import pandas as pd
import numpy as np
from pathlib import Path


def load_model_and_artifacts(
    model_path,
    scaler_path,
    imputer_path,
    feature_names_path
):
    """
    Load model, scaler, imputer, and feature names from pkl/json files.

    Args:
        model_path: Path to model.pkl
        scaler_path: Path to scaler.pkl
        imputer_path: Path to imputer.pkl
        feature_names_path: Path to feature_names.json

    Returns:
        tuple: (model, scaler, imputer, feature_names)
    """
    print(f"Loading artifacts from files...\n")

    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"✓ Model loaded from {model_path}")

    # Load scaler
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print(f"✓ Scaler loaded from {scaler_path}")

    # Load imputer
    with open(imputer_path, 'rb') as f:
        imputer = pickle.load(f)
    print(f"✓ Imputer loaded from {imputer_path}")

    # Load feature names
    with open(feature_names_path, 'r') as f:
        feature_names = json.load(f)
    print(f"✓ Feature names loaded from {feature_names_path} ({len(feature_names)} features)\n")

    return model, scaler, imputer, feature_names


def preprocess_data(data, scaler, imputer, feature_names):
    """
    Preprocess raw input data using loaded transformers.

    Args:
        data: Raw input (dict or DataFrame)
        scaler: Fitted StandardScaler
        imputer: Fitted SimpleImputer
        feature_names: Expected feature names from training

    Returns:
        DataFrame: Preprocessed data ready for prediction
    """
    # Convert dict to DataFrame
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    else:
        data = data.copy()

    # Binary Encoding
    if 'Sex' in data.columns:
        data['Sex'] = data['Sex'].map({'M': 1, 'F': 0})

    if 'ExerciseAngina' in data.columns:
        data['ExerciseAngina'] = data['ExerciseAngina'].map({'Y': 1, 'N': 0})

    # One-hot encoding (same guard style as DAG preprocessing)
    categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
    categorical_to_encode = [
        col for col in categorical_features
        if col in data.columns and data[col].dtype == 'object'
    ]
    data = pd.get_dummies(data, columns=categorical_to_encode, drop_first=True)

    # Keep column naming consistent with training preprocessing.
    data.columns = data.columns.str.strip()

    # Impute Cholesterol
    data['Cholesterol'] = data['Cholesterol'].replace(0, np.nan)
    if 'Cholesterol' in data.columns:
        data[['Cholesterol']] = imputer.transform(data[['Cholesterol']])

    # Scale numeric features
    numeric = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    cols_to_scale = [col for col in numeric if col in data.columns]
    if cols_to_scale:
        data[cols_to_scale] = scaler.transform(data[cols_to_scale])

    # Align to training schema: add missing columns as 0 and drop unexpected columns.
    missing_cols = [col for col in feature_names if col not in data.columns]
    for col in missing_cols:
        data[col] = 0

    data = data[feature_names]

    return data


def predict(data, model, scaler, imputer, feature_names):
    """
    Make prediction on preprocessed data.

    Args:
        data: Raw input (dict or DataFrame)
        model: Trained model
        scaler: Fitted StandardScaler
        imputer: Fitted SimpleImputer
        feature_names: Expected feature names

    Returns:
        dict: Prediction results
    """
    # Preprocess
    X = preprocess_data(data, scaler, imputer, feature_names)

    # Predict
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    # Format results
    results = []
    for idx, (pred, proba) in enumerate(zip(predictions, probabilities)):
        results.append({
            'sample': idx,
            'prediction': int(pred),
            'risk_level': 'High Risk' if pred == 1 else 'Low Risk',
            'disease_probability': float(proba[1]),
            'confidence': float(max(proba))
        })

    return results


# Example usage
if __name__ == "__main__":
    # Specify paths to pkl files
    model_path = "./model.pkl"
    scaler_path = "./scaler.pkl"
    imputer_path = "./imputer.pkl"
    feature_names_path = "./feature_names.json"

    # Load model and artifacts
    model, scaler, imputer, feature_names = load_model_and_artifacts(
        model_path=model_path,
        scaler_path=scaler_path,
        imputer_path=imputer_path,
        feature_names_path=feature_names_path
    )

    # Example 1: Single prediction
    print("=" * 70)
    print("EXAMPLE 1: Single Sample Prediction")
    print("=" * 70)

    sample1 = {
        'Age': 45,
        'Sex': 'M',
        'ChestPainType': 'ATA',
        'RestingBP': 120,
        'Cholesterol': 200,
        'FastingBS': 0,
        'RestingECG': 'Normal',
        'MaxHR': 150,
        'ExerciseAngina': 'N',
        'Oldpeak': 1.2,
        'ST_Slope': 'Up'
    }

    results = predict(sample1, model, scaler, imputer, feature_names)
    for r in results:
        print(f"Risk Level: {r['risk_level']}")
        print(f"Disease Probability: {r['disease_probability']:.2%}")
        print(f"Confidence: {r['confidence']:.2%}\n")

    # Example 2: Batch prediction
    print("=" * 70)
    print("EXAMPLE 2: Batch Prediction (3 samples)")
    print("=" * 70)

    samples = pd.DataFrame([
        {
            'Age': 35,
            'Sex': 'F',
            'ChestPainType': 'ASY',
            'RestingBP': 110,
            'Cholesterol': 180,
            'FastingBS': 0,
            'RestingECG': 'Normal',
            'MaxHR': 160,
            'ExerciseAngina': 'N',
            'Oldpeak': 0.5,
            'ST_Slope': 'Up'
        },
        {
            'Age': 60,
            'Sex': 'M',
            'ChestPainType': 'NAP',
            'RestingBP': 140,
            'Cholesterol': 280,
            'FastingBS': 1,
            'RestingECG': 'ST',
            'MaxHR': 120,
            'ExerciseAngina': 'Y',
            'Oldpeak': 3.0,
            'ST_Slope': 'Down'
        },
        {
            'Age': 50,
            'Sex': 'F',
            'ChestPainType': 'TA',
            'RestingBP': 125,
            'Cholesterol': 220,
            'FastingBS': 0,
            'RestingECG': 'Normal',
            'MaxHR': 140,
            'ExerciseAngina': 'N',
            'Oldpeak': 1.5,
            'ST_Slope': 'Flat'
        }
    ])

    results = predict(samples, model, scaler, imputer, feature_names)
    for r in results:
        print(f"Sample {r['sample']}: {r['risk_level']} "
              f"(Disease Probability: {r['disease_probability']:.2%})")
