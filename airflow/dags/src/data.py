import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification


# Path to local heart.csv file (relative to project root)
DATASET_PATH = Path(__file__).parent.parent.parent.parent / "data" / "raw" / "heart.csv"


def generate_initial_data():
    dataset_path = DATASET_PATH

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    with dataset_path.open(newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        rows = list(reader)

    if not rows:
        raise ValueError(f"Dataset file is empty: {dataset_path}")

    fieldnames = reader.fieldnames or []
    target_column = next(
        (
            column_name
            for column_name in ("target", "output", "class", "label", "y")
            if column_name in fieldnames
        ),
        fieldnames[-1],
    )

    feature_columns = [column_name for column_name in fieldnames if column_name != target_column]
    X = np.array([[float(row[column_name]) for column_name in feature_columns] for row in rows])
    y = np.array([float(row[target_column]) for row in rows])
    return X, y


def generate_drifted_data():
    return make_classification(
        n_samples=500,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=2,
        class_sep=0.5,
        flip_y=0.1,
        random_state=1337
    )
