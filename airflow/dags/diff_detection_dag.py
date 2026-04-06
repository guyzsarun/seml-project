from datetime import timedelta
import importlib
from pathlib import Path
import sys

from airflow.decorators import dag, task
from airflow.utils.dates import days_ago

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

config_module = importlib.import_module("config")
data_module = importlib.import_module("data")
drift_module = importlib.import_module("drift")
trigger_dagrun_module = importlib.import_module("airflow.operators.trigger_dagrun")

DRIFT_DATA_PATH = config_module.DRIFT_DATA_PATH
DRIFT_DETECTOR_PATH = config_module.DRIFT_DETECTOR_PATH
P_VALUE_THRESHOLD = config_module.P_VALUE_THRESHOLD
TRAIN_DATA_PATH = config_module.TRAIN_DATA_PATH
generate_drifted_data = data_module.generate_drifted_data
generate_initial_data = data_module.generate_initial_data
detect_drift = drift_module.detect_drift
initialize_detector = drift_module.initialize_detector
load_detector = drift_module.load_detector
save_detector = drift_module.save_detector
TriggerDagRunOperator = trigger_dagrun_module.TriggerDagRunOperator

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


@dag(
    default_args=DEFAULT_ARGS,
    schedule="@daily",
    start_date=days_ago(1),
    catchup=False,
    description="Detect drift from heart.csv and heart_test.csv, then trigger grid search when drift is found.",
    tags=["heart_disease", "drift_detection"],
)
def diff_detection_dag():

    @task
    def initialize_reference_detector():
        X_ref, _ = generate_initial_data()
        detector = initialize_detector(X_ref, P_VALUE_THRESHOLD)

        save_detector(detector, DRIFT_DETECTOR_PATH)
        print(f"Reference dataset: {TRAIN_DATA_PATH}")
        print(f"Reference rows: {len(X_ref)}")
        return DRIFT_DETECTOR_PATH

    @task
    def detect_incoming_data_drift(detector_path):
        detector = load_detector(detector_path)

        X_new, y_new = generate_drifted_data()
        is_drift = detect_drift(detector, X_new)

        print(f"Incoming dataset: {DRIFT_DATA_PATH}")
        print(f"Incoming rows: {len(X_new)}")
        print(f"Incoming labels: {len(y_new)}")
        print("Drift detected?", bool(is_drift))
        return {
            "is_drift": bool(is_drift),
            "reference_dataset": str(TRAIN_DATA_PATH),
            "incoming_dataset": str(DRIFT_DATA_PATH),
        }

    @task.branch
    def choose_retraining_path(result):
        if result["is_drift"]:
            print("Drift detected. Triggering heart disease grid search DAG.")
            return "trigger_heart_gridsearch"

        print("No drift detected. Skipping heart disease grid search.")
        return "skip_gridsearch"

    @task
    def skip_gridsearch():
        print("No drift detected. Nothing to retrain.")

    detector_path = initialize_reference_detector()
    drift_result = detect_incoming_data_drift(detector_path)
    branch = choose_retraining_path(drift_result)

    trigger_heart_gridsearch = TriggerDagRunOperator(
        task_id="trigger_heart_gridsearch",
        trigger_dag_id="heart_disease_gridsearch_pipeline",
        conf={
            "triggered_by": "diff_detection_dag",
            "source_run_id": "{{ run_id }}",
            "drift_detected": True,
            "reference_dataset": str(TRAIN_DATA_PATH),
            "incoming_dataset": str(DRIFT_DATA_PATH),
        },
        wait_for_completion=False,
    )
    skip_task = skip_gridsearch()

    branch >> trigger_heart_gridsearch
    branch >> skip_task


diff_detection_dag()