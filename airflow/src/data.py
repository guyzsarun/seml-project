import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from config import DVC_REPO_DIR, DRIFT_DATABASE_URL, INFERENCE_TABLE_NAME, REFERENCE_TABLE_NAME, SNAPSHOTS_DIR, TARGET_COLUMN
from heart_preprocessing import CANONICAL_COLUMN_NAMES, load_heart_data, prepare_reference_features, transform_inference_dataframe

FEATURE_STORE_COLUMNS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp",
    "cholesterol",
    "fasting_bs",
    "resting_ecg",
    "max_hr",
    "exercise_angina",
    "oldpeak",
    "st_slope",
]
MODEL_TO_STORE_RENAME_MAP = {
    "Age": "age",
    "Sex": "sex",
    "ChestPainType": "chest_pain_type",
    "RestingBP": "resting_bp",
    "Cholesterol": "cholesterol",
    "FastingBS": "fasting_bs",
    "RestingECG": "resting_ecg",
    "MaxHR": "max_hr",
    "ExerciseAngina": "exercise_angina",
    "Oldpeak": "oldpeak",
    "ST_Slope": "st_slope",
    TARGET_COLUMN: "prediction_result",
}
STORE_TO_MODEL_RENAME_MAP = {value: key for key, value in MODEL_TO_STORE_RENAME_MAP.items()}
REFERENCE_DATA_ORIGIN = "bootstrap_training_data"
INFERENCE_DATA_ORIGIN = "inference_archive"


def _validate_table_name(table_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise ValueError(f"Invalid table name: {table_name}")
    return table_name


@lru_cache(maxsize=1)
def _get_engine():
    return create_engine(DRIFT_DATABASE_URL)


def _read_dataframe(query: str) -> pd.DataFrame:
    connection = _get_engine().raw_connection()
    try:
        return pd.read_sql_query(query, connection)
    finally:
        connection.close()


def _snapshot_version() -> str:
    return datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")


def _file_md5(file_path: Path) -> str:
    digest = hashlib.md5()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_dvc_add(paths: list[Path]) -> None:
    repo_dir = Path(DVC_REPO_DIR)
    if not (repo_dir / ".dvc").exists():
        raise FileNotFoundError(f"DVC repository not found at: {repo_dir}")

    relative_paths = [path.relative_to(repo_dir).as_posix() for path in paths]
    command = [sys.executable, "-m", "dvc", "add", *relative_paths]
    completed = subprocess.run(
        command,
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout.strip():
        print(completed.stdout.strip())
    if completed.stderr.strip():
        print(completed.stderr.strip())


def _ensure_prediction_stores() -> tuple[str, str]:
    inference_table = _validate_table_name(INFERENCE_TABLE_NAME)
    reference_table = _validate_table_name(REFERENCE_TABLE_NAME)
    archived_index = f"idx_{reference_table}_archived_at"

    with _get_engine().begin() as connection:
        connection.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {inference_table} (
                    id SERIAL PRIMARY KEY,
                    prediction_id VARCHAR(64) UNIQUE NOT NULL,
                    timestamp TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    age INTEGER,
                    sex VARCHAR(8),
                    chest_pain_type VARCHAR(16),
                    resting_bp INTEGER,
                    cholesterol INTEGER,
                    fasting_bs INTEGER,
                    resting_ecg VARCHAR(16),
                    max_hr INTEGER,
                    exercise_angina VARCHAR(8),
                    oldpeak DOUBLE PRECISION,
                    st_slope VARCHAR(16),
                    prediction_result INTEGER
                )
                """
            )
        )
        connection.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {reference_table} (
                    id SERIAL PRIMARY KEY,
                    source_prediction_id VARCHAR(64) UNIQUE,
                    source_timestamp TIMESTAMP WITHOUT TIME ZONE,
                    archived_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
                    data_origin VARCHAR(64) NOT NULL,
                    age INTEGER,
                    sex VARCHAR(8),
                    chest_pain_type VARCHAR(16),
                    resting_bp INTEGER,
                    cholesterol INTEGER,
                    fasting_bs INTEGER,
                    resting_ecg VARCHAR(16),
                    max_hr INTEGER,
                    exercise_angina VARCHAR(8),
                    oldpeak DOUBLE PRECISION,
                    st_slope VARCHAR(16),
                    prediction_result INTEGER
                )
                """
            )
        )
        connection.execute(
            text(f"CREATE INDEX IF NOT EXISTS {archived_index} ON {reference_table} (archived_at)")
        )

    return inference_table, reference_table


def _table_row_count(table_name: str) -> int:
    count_df = _read_dataframe(f"SELECT COUNT(*) AS row_count FROM {table_name}")
    return int(count_df.iloc[0]["row_count"])


def _records_to_model_dataframe(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMN_NAMES)

    normalized = records.rename(columns=STORE_TO_MODEL_RENAME_MAP)
    missing_columns = [column_name for column_name in CANONICAL_COLUMN_NAMES if column_name not in normalized.columns]
    if missing_columns:
        raise ValueError(f"Prediction store is missing required columns: {missing_columns}")

    return normalized[CANONICAL_COLUMN_NAMES].copy()


def _seed_reference_store_if_needed(reference_table: str) -> int:
    existing_rows = _table_row_count(reference_table)
    if existing_rows > 0:
        return existing_rows

    bootstrap_df = load_heart_data().copy()
    bootstrap_df = bootstrap_df[CANONICAL_COLUMN_NAMES].rename(columns=MODEL_TO_STORE_RENAME_MAP)
    bootstrap_df.insert(0, "data_origin", REFERENCE_DATA_ORIGIN)
    bootstrap_df.insert(0, "archived_at", datetime.utcnow())
    bootstrap_df.insert(0, "source_timestamp", pd.NaT)
    bootstrap_df.insert(0, "source_prediction_id", None)

    with _get_engine().begin() as connection:
        bootstrap_df.to_sql(reference_table, connection, if_exists="append", index=False, method="multi")

    return len(bootstrap_df)


def _load_reference_records() -> pd.DataFrame:
    _, reference_table = _ensure_prediction_stores()
    _seed_reference_store_if_needed(reference_table)
    return _read_dataframe(
        f"""
        SELECT {', '.join(FEATURE_STORE_COLUMNS)}, prediction_result
        FROM {reference_table}
        ORDER BY archived_at ASC, id ASC
        """
    )


def _load_inference_records() -> pd.DataFrame:
    inference_table, _ = _ensure_prediction_stores()
    return _read_dataframe(
        f"""
        SELECT prediction_id, timestamp, {', '.join(FEATURE_STORE_COLUMNS)}, prediction_result
        FROM {inference_table}
        ORDER BY timestamp ASC NULLS LAST, id ASC
        """
    )


def generate_initial_data():
    reference_df = _records_to_model_dataframe(_load_reference_records())
    reference_features, reference_target, _ = prepare_reference_features(reference_df)
    return reference_features.to_numpy(dtype=float), reference_target


def generate_drifted_data():
    reference_df = _records_to_model_dataframe(_load_reference_records())
    _, _, preprocessor = prepare_reference_features(reference_df)

    inference_records = _load_inference_records()
    if inference_records.empty:
        empty_features = pd.DataFrame(columns=preprocessor["reference_columns"]).to_numpy(dtype=float)
        empty_target = pd.Series(dtype=int).to_numpy()
        return empty_features, empty_target

    inference_df = _records_to_model_dataframe(inference_records)
    incoming_features = transform_inference_dataframe(inference_df, preprocessor)
    incoming_target = inference_df[TARGET_COLUMN].to_numpy()
    return incoming_features.to_numpy(dtype=float), incoming_target


def export_reference_snapshot() -> dict:
    reference_table = _ensure_prediction_stores()[1]
    reference_df = _records_to_model_dataframe(_load_reference_records())

    snapshot_version = _snapshot_version()
    snapshot_dir = Path(SNAPSHOTS_DIR) / snapshot_version
    snapshot_dir.mkdir(parents=True, exist_ok=False)

    snapshot_path = snapshot_dir / "reference_dataset.csv"
    manifest_path = snapshot_dir / "manifest.json"

    reference_df.to_csv(snapshot_path, index=False)
    manifest = {
        "dataset_version": snapshot_version,
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "reference_table": reference_table,
        "row_count": int(len(reference_df)),
        "columns": list(reference_df.columns),
        "snapshot_path": snapshot_path.as_posix(),
    }

    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")

    manifest["snapshot_md5"] = _file_md5(snapshot_path)
    manifest["manifest_md5"] = _file_md5(manifest_path)

    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")

    _run_dvc_add([snapshot_path, manifest_path])

    return {
        "dataset_version": snapshot_version,
        "row_count": manifest["row_count"],
        "snapshot_path": snapshot_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "snapshot_md5": manifest["snapshot_md5"],
        "manifest_md5": manifest["manifest_md5"],
    }


def archive_inference_data() -> int:
    inference_table, reference_table = _ensure_prediction_stores()

    with _get_engine().begin() as connection:
        deleted_rows = connection.execute(
            text(
                f"""
                WITH candidates AS (
                    SELECT
                        p.prediction_id,
                        p.timestamp,
                        {', '.join(f'p.{column_name}' for column_name in FEATURE_STORE_COLUMNS)},
                        p.prediction_result
                    FROM {inference_table} p
                    LEFT JOIN {reference_table} r
                        ON r.source_prediction_id = p.prediction_id
                    WHERE r.source_prediction_id IS NULL
                ),
                inserted AS (
                    INSERT INTO {reference_table} (
                        source_prediction_id,
                        source_timestamp,
                        archived_at,
                        data_origin,
                        {', '.join(FEATURE_STORE_COLUMNS)},
                        prediction_result
                    )
                    SELECT
                        prediction_id,
                        timestamp,
                        CURRENT_TIMESTAMP,
                        '{INFERENCE_DATA_ORIGIN}',
                        {', '.join(FEATURE_STORE_COLUMNS)},
                        prediction_result
                    FROM candidates
                    RETURNING source_prediction_id
                )
                DELETE FROM {inference_table} p
                USING inserted i
                WHERE p.prediction_id = i.source_prediction_id
                RETURNING p.prediction_id
                """
            )
        ).fetchall()

    return len(deleted_rows)