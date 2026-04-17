from datetime import timedelta
import importlib
from pathlib import Path
import sys

from airflow.decorators import dag, task
import pendulum

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

config_module = importlib.import_module("config")
data_module = importlib.import_module("data")
drift_module = importlib.import_module("drift")
trigger_dagrun_module = importlib.import_module("airflow.operators.trigger_dagrun")

DRIFT_DATA_PATH = config_module.DRIFT_DATA_PATH
DRIFT_DETECTOR_PATH = config_module.DRIFT_DETECTOR_PATH
INFERENCE_TABLE_NAME = config_module.INFERENCE_TABLE_NAME
P_VALUE_THRESHOLD = config_module.P_VALUE_THRESHOLD
REFERENCE_TABLE_NAME = config_module.REFERENCE_TABLE_NAME
TRAIN_DATA_PATH = config_module.TRAIN_DATA_PATH
archive_inference_data = data_module.archive_inference_data
export_reference_snapshot = data_module.export_reference_snapshot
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
LOCAL_TIMEZONE = pendulum.timezone("Asia/Bangkok")


@dag(
    default_args=DEFAULT_ARGS,
    schedule="@daily",
    start_date=pendulum.datetime(2026, 4, 9, 0, 0, tz=LOCAL_TIMEZONE),
    catchup=False,
    description="Detect drift between archived backend inference history and new inference rows, then trigger retraining when drift is found.",
    tags=["heart_disease", "drift_detection"],
)
def diff_detection_dag():

    @task
    def initialize_reference_detector():
        X_ref, _ = generate_initial_data()
        detector = initialize_detector(X_ref, P_VALUE_THRESHOLD)

        save_detector(detector, DRIFT_DETECTOR_PATH)
        print(f"Reference store: {REFERENCE_TABLE_NAME}")
        print(f"Bootstrap source when empty: {TRAIN_DATA_PATH}")
        print(f"Reference rows: {len(X_ref)}")
        return DRIFT_DETECTOR_PATH

    @task
    def detect_incoming_data_drift(detector_path):
        detector = load_detector(detector_path)

        X_new, y_new = generate_drifted_data()
        if len(X_new) == 0:
            print(f"Incoming store: {INFERENCE_TABLE_NAME}")
            print("Incoming rows: 0")
            print("No new inference rows found. Skipping drift detection.")
            return {
                "is_drift": False,
                "has_incoming_data": False,
                "reference_dataset": REFERENCE_TABLE_NAME,
                "incoming_dataset": INFERENCE_TABLE_NAME,
            }

        is_drift = detect_drift(detector, X_new)

        print(f"Incoming store: {INFERENCE_TABLE_NAME}")
        print(f"Incoming rows: {len(X_new)}")
        print(f"Incoming labels: {len(y_new)}")
        print("Drift detected?", bool(is_drift))
        return {
            "is_drift": bool(is_drift),
            "has_incoming_data": True,
            "reference_dataset": REFERENCE_TABLE_NAME,
            "incoming_dataset": INFERENCE_TABLE_NAME,
        }

    @task.branch
    def choose_retraining_path(result):
        if result["has_incoming_data"] and result["is_drift"]:
            print("Drift detected. Triggering heart disease grid search DAG.")
            return "trigger_heart_gridsearch"

        print("No drift detected. Skipping heart disease grid search.")
        return "skip_gridsearch"

    @task
    def skip_gridsearch():
        print("No drift detected. Nothing to retrain.")

    @task(trigger_rule="none_failed_min_one_success")
    def archive_processed_inference():
        archived_rows = archive_inference_data()
        print(
            f"Archived {archived_rows} processed rows from {INFERENCE_TABLE_NAME} to {REFERENCE_TABLE_NAME}."
        )
        return archived_rows

    @task
    def export_reference_snapshot_to_dvc(archived_rows):
        snapshot_metadata = export_reference_snapshot()
        print(f"Archived rows before snapshot: {archived_rows}")
        print(f"Snapshot version: {snapshot_metadata['dataset_version']}")
        print(f"Snapshot rows: {snapshot_metadata['row_count']}")
        print(f"Snapshot file: {snapshot_metadata['snapshot_path']}")
        print(f"Manifest file: {snapshot_metadata['manifest_path']}")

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
            "reference_dataset": REFERENCE_TABLE_NAME,
            "incoming_dataset": INFERENCE_TABLE_NAME,
        },
        wait_for_completion=False,
    )
    skip_task = skip_gridsearch()
    archive_task = archive_processed_inference()
    snapshot_task = export_reference_snapshot_to_dvc(archive_task)

    branch >> trigger_heart_gridsearch
    branch >> skip_task
    trigger_heart_gridsearch >> archive_task
    skip_task >> archive_task
    archive_task >> snapshot_task


diff_detection_dag()