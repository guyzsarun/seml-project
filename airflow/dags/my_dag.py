from datetime import timedelta
import importlib
import os
from pathlib import Path
import sys

import mlflow
import numpy as np
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from mlflow.tracking import MlflowClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

config_module = importlib.import_module("config")
data_module = importlib.import_module("data")
drift_module = importlib.import_module("drift")
evaluation_module = importlib.import_module("evaluation")
registry_module = importlib.import_module("registry")
training_module = importlib.import_module("training")

DRIFT_DETECTOR_PATH = config_module.DRIFT_DETECTOR_PATH
EXPERIMENT_NAME = config_module.EXPERIMENT_NAME
MODEL_NAME = config_module.MODEL_NAME
P_VALUE_THRESHOLD = config_module.P_VALUE_THRESHOLD
generate_drifted_data = data_module.generate_drifted_data
generate_initial_data = data_module.generate_initial_data
detect_drift = drift_module.detect_drift
initialize_detector = drift_module.initialize_detector
load_detector = drift_module.load_detector
save_detector = drift_module.save_detector
evaluate = evaluation_module.evaluate
archive_previous_versions = registry_module.archive_previous_versions
move_to_staging = registry_module.move_to_staging
promote_to_production = registry_module.promote_to_production
register_model = registry_module.register_model
train_model = training_module.train_model

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def format_metrics(label, metrics):
    return (
        f"{label} metrics -> accuracy: {metrics['accuracy']:.4f}, "
        f"f1: {metrics['f1']:.4f}, recall: {metrics['recall']:.4f}"
    )


def log_metrics(prefix, metrics):
    mlflow.log_metrics({f"{prefix}_{name}": value for name, value in metrics.items()})


def configure_mlflow():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.sklearn.autolog()
    return MlflowClient()

@dag(
    default_args=DEFAULT_ARGS,
    schedule="@daily",
    start_date=days_ago(1),
    catchup=False,
)
def my_pipeline():

    @task
    def train_champion():
        client = configure_mlflow()
        X, y = generate_initial_data() #Load Dataset

        #Check Production Model Exists
        production_versions = [
            version
            for version in client.search_model_versions(f"name='{MODEL_NAME}'")
            if version.current_stage == "Production"
        ]
        if production_versions:
            print("Production model already exists. Skipping training.")
            return {
                "X_ref": X.tolist(),
            }

        #Champion Model Training
        with mlflow.start_run(run_name="Champion Training"):
            model = train_model(X, y)
            champion_metrics = evaluate(model, X, y)
            log_metrics("champion_train", champion_metrics)
            print(format_metrics("Champion", champion_metrics))

            input_example = X[:5]
            register_model(model, MODEL_NAME, input_example)
            latest_version = max(
                int(model_version.version)
                for model_version in client.search_model_versions(f"name='{MODEL_NAME}'")
            )
            promote_to_production(MODEL_NAME, latest_version)

        return {
            "X_ref": X.tolist(),
        }

    @task
    def initialize_drift(ref_data):
        X_ref = np.array(ref_data["X_ref"])
        detector = initialize_detector(X_ref, P_VALUE_THRESHOLD) #Create Drift Detector

        path = DRIFT_DETECTOR_PATH
        save_detector(detector, path)
        return path

    @task
    def monitor_and_branch(detector_path):
        detector = load_detector(detector_path)

        X_new, y_new = generate_drifted_data() #Load Inference Dataset
        is_drift = detect_drift(detector, X_new) #Compare Inference Dataset with Reference Dataset
        print("Drift detected?", is_drift)
        return {
            "is_drift": bool(is_drift),
            "X_new": X_new.tolist(),
            "y_new": y_new.tolist(),
        }

    @task
    def retrain_if_needed(data):
        client = configure_mlflow()

        if not data["is_drift"]:
            print("No drift detected.")
            return "no_retraining"

        X_ref, y_ref = generate_initial_data()
        X_new = np.array(data["X_new"])
        y_new = np.array(data["y_new"])
        X_retrain = np.vstack([X_ref, X_new])
        y_retrain = np.concatenate([y_ref, y_new])

        champion_uri = f"models:/{MODEL_NAME}/Production"
        champion = mlflow.sklearn.load_model(champion_uri)

        with mlflow.start_run(run_name="Challenger Evaluation"):
            challenger = train_model(X_retrain, y_retrain) #Train Challenger Model (Old + New Data)

            champion_metrics = evaluate(champion, X_new, y_new)
            challenger_metrics = evaluate(challenger, X_new, y_new)
            log_metrics("champion_eval", champion_metrics)
            log_metrics("challenger_eval", challenger_metrics)
            print(format_metrics("Champion", champion_metrics))
            print(format_metrics("Challenger", challenger_metrics))
            input_example = X_new[:5]
            register_model(challenger, MODEL_NAME, input_example)
            model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            new_version_number = max(int(v.version) for v in model_versions)

            if challenger_metrics["accuracy"] > champion_metrics["accuracy"]:
                archive_previous_versions(MODEL_NAME) #Archive Old Production Model
                promote_to_production(MODEL_NAME, new_version_number) #Promote Challenger to Production
                mlflow.log_param("winner", "challenger")
                print(f"Version {new_version_number} has been promoted to Production.")
                return "promoted challenger"
            else:
                move_to_staging(MODEL_NAME, new_version_number)
                mlflow.log_param("winner", "champion")
                print(
                    f"Champion is still better. Keeping current Production model and moving challenger version {new_version_number} to Staging."
                )
                return "staged_challenger"

    ref = train_champion()
    detector = initialize_drift(ref)
    drift_result = monitor_and_branch(detector)
    retrain_if_needed(drift_result)

my_pipeline()
