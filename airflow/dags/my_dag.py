from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from datetime import timedelta
import mlflow
import numpy as np
import os
import copy

from config import *
from data import *
from training import *
from drift import *
from evaluation import *
from registry import *
from sklearn.metrics import accuracy_score

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

def clean_up():
    try:
        model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        for v in model_versions:
            if v.current_stage != "Archived":
                client.transition_model_version_stage(
                    name=v.name, version=v.version, stage="Archived"
                )
        print(f"Archived previous versions of model '{MODEL_NAME}'.")
    except Exception:
        print(f"Model '{MODEL_NAME}' not found, no cleanup needed.")

version = 1
@dag(
    default_args=DEFAULT_ARGS,
    schedule="@daily",
    start_date=days_ago(1),
    catchup=False,
)
def my_pipeline():

    #from mlflow.tracking import MlflowClient
    #client = MlflowClient()

    version = 1
    @task
    def train_champion():
        clean_up()
        from mlflow.tracking import MlflowClient
        client = MlflowClient()

        mlflow.sklearn.autolog()
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            client.create_experiment(EXPERIMENT_NAME)
        mlflow.set_experiment(EXPERIMENT_NAME)

        X, y = generate_initial_data()
        #model = None
        with mlflow.start_run(run_name="Champion Training ..."):
            model = train_model(X, y)
            accuracy = model.score(X, y)
            print(f"Champion trained with accuracy: {accuracy:.4f}")

            input_example = X[:5]
            #model_info = register_model(model, MODEL_NAME, input_example)
            register_model(model, MODEL_NAME, input_example)
            #promote_to_production(MODEL_NAME, model_info.registered_model_version.version)
            promote_to_production(MODEL_NAME, version)
        # print("Champion version:", model_info.registered_model_version)
        return {
            "X_ref": X.tolist(),
            "y_ref": y.tolist(),
        }

    @task
    def initialize_drift(ref_data):
        X_ref = np.array(ref_data["X_ref"])
        detector = initialize_detector(X_ref, P_VALUE_THRESHOLD)

        path = "/tmp/drift_detector.pkl"
        save_detector(detector, path)
        return path

    @task
    def monitor_and_branch(detector_path):
        detector = load_detector(detector_path)

        X_new, y_new = generate_drifted_data()
        is_drift = detect_drift(detector, X_new)
        print("Drift detected?", is_drift)
        return {
            "is_drift": bool(is_drift),
            "X_new": X_new.tolist(),
            "y_new": y_new.tolist(),
        }

    @task
    def retrain_if_needed(data):
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        mlflow.sklearn.autolog()
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        mlflow.set_experiment(EXPERIMENT_NAME)

        if not data["is_drift"]:
            print("No drift detected.")
            return "no_retraining"

        X_new = np.array(data["X_new"])
        y_new = np.array(data["y_new"])

        champion_uri = f"models:/{MODEL_NAME}/Production"
        champion = mlflow.sklearn.load_model(champion_uri)

        challenger = copy.deepcopy(champion)

        with mlflow.start_run(run_name="Challenger Evaluation"):
            if hasattr(challenger, "partial_fit"):
                challenger = challenger.partial_fit(X_new, y_new)
            else:
                challenger = challenger.fit(X_new, y_new)

            champion_acc = evaluate(champion, X_new, y_new)
            challenger_acc = evaluate(challenger, X_new, y_new)
            print(f"Champion accuracy: {champion_acc:.4f}")
            print(f"Challenger accuracy: {challenger_acc:.4f}")
            input_example = X_new[:5]

            if challenger_acc > champion_acc:
                register_model(challenger, MODEL_NAME, input_example)
                model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
                new_version_number = max(int(v.version) for v in model_versions)

                archive_previous_versions(MODEL_NAME)
                promote_to_production(MODEL_NAME, new_version_number)
                print(f"Version {new_version_number} has been promoted to Production.")
                return "promoted challenger"
            else:
                print("Champion is still better. Keeping current Production model.")
                return "kept_champion"

    ref = train_champion()
    detector = initialize_drift(ref)
    drift_result = monitor_and_branch(detector)
    retrain_if_needed(drift_result)

my_pipeline()
