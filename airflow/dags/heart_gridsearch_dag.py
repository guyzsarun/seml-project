"""
Heart Disease Grid Search DAG
Performs hyperparameter grid search for multiple ML models to predict heart disease
"""

from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from datetime import timedelta
import mlflow
import numpy as np
import os
import json
import base64
import pickle
import tempfile

from src.config import *
from src.heart_preprocessing import preprocess_for_serialization
from src.gridsearch_models import get_model_configs,get_quick_model_configs
from src.gridsearch_utils import run_gridsearch_pipeline
from src.registry import register_model, promote_to_production

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


@dag(
    default_args=DEFAULT_ARGS,
    schedule=None,  # Manual trigger only
    start_date=days_ago(1),
    catchup=False,
    description="Grid Search hyperparameter tuning for Heart Disease prediction models",
    tags=["heart_disease", "grid_search", "hyperparameter_tuning"],
)
def heart_disease_gridsearch_pipeline():
    """
    DAG for performing grid search on multiple models for heart disease prediction.

    Pipeline:
    1. Load and preprocess heart disease data
    2. Run grid search for each model in parallel
    3. Compare results and select champion
    4. Register champion model to MLflow
    """

    @task
    def load_and_preprocess_data():
        """
        Load heart disease dataset and apply preprocessing pipeline.

        Returns:
            dict: Preprocessed data (train/test splits) in serializable format
        """
        print("=" * 60)
        print("STEP 1: Loading and Preprocessing Heart Disease Data")
        print("=" * 60)

        data = preprocess_for_serialization(test_size=0.2, random_state=42)

        print(f"\nData preprocessing complete:")
        print(f"  Training samples: {data['train_shape'][0]}")
        print(f"  Test samples: {data['test_shape'][0]}")
        print(f"  Features: {data['train_shape'][1]}")
        print(f"  Feature names: {len(data['feature_names'])}")

        return data

    @task
    def gridsearch_random_forest(data):
        """Perform grid search for Random Forest model."""
        return run_single_gridsearch("Random Forest", data)

    @task
    def gridsearch_xgboost(data):
        """Perform grid search for XGBoost model."""
        return run_single_gridsearch("XGBoost", data)

    @task
    def gridsearch_lightgbm(data):
        """Perform grid search for LightGBM model."""
        return run_single_gridsearch("LightGBM", data)

    @task
    def gridsearch_mlp(data):
        """Perform grid search for MLP Neural Network model."""
        return run_single_gridsearch("MLP Neural Network", data)

    def run_single_gridsearch(model_name, data):
        """
        Helper function to run grid search for a single model.

        Args:
            model_name (str): Name of the model to search
            data (dict): Preprocessed data dictionary

        Returns:
            dict: Grid search results for this model
        """
        # Setup MLflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))

        from mlflow.tracking import MlflowClient
        client = MlflowClient()

        experiment_name = "Heart_Disease_GridSearch"
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            client.create_experiment(experiment_name)
        mlflow.set_experiment(experiment_name)

        # Convert data back to numpy arrays
        X_train = np.array(data['X_train'])
        y_train = np.array(data['y_train'])
        X_test = np.array(data['X_test'])
        y_test = np.array(data['y_test'])

        # Get model configuration
        model_configs = get_model_configs()
        # model_configs = get_quick_model_configs()
        if model_name not in model_configs:
            raise ValueError(f"Model {model_name} not found in configurations")

        config = model_configs[model_name]

        # Run grid search pipeline
        with mlflow.start_run(run_name=f"GridSearch_{model_name}"):
            results = run_gridsearch_pipeline(
                model_name=model_name,
                model=config['model'],
                param_grid=config['param_grid'],
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                cv=5,
                scoring='recall'
            )

        # Make results JSON serializable
        serializable_results = {
            'model_name': results['model_name'],
            'best_params': {k: str(v) for k, v in results['best_params'].items()},
            'cv_score': float(results['cv_score']),
            'test_accuracy': float(results['test_accuracy']),
            'test_precision': float(results['test_precision']),
            'test_recall': float(results['test_recall']),
            'test_f1': float(results['test_f1']),
            'total_combinations_tested': int(results['total_combinations_tested'])
        }

        return serializable_results

    @task
    def compare_and_select_champion(rf_results, xgb_results, lgbm_results,
                                    mlp_results):
        """
        Compare all grid search results and select the champion model.

        Args:
            rf_results, xgb_results, lgbm_results, mlp_results, svc_results:
                Grid search results from each model

        Returns:
            dict: Champion model information
        """
        print("\n" + "=" * 60)
        print("COMPARING ALL MODELS - SELECTING CHAMPION")
        print("=" * 60)

        all_results = [
            rf_results,
            xgb_results,
            lgbm_results,
            mlp_results
        ]

        # Print comparison table
        print(f"\n{'Model':<20} {'CV Recall':<12} {'Test Recall':<12} {'Test Acc':<12} {'Test F1':<12}")
        print("-" * 68)

        for result in all_results:
            print(f"{result['model_name']:<20} "
                  f"{result['cv_score']:<12.4f} "
                  f"{result['test_recall']:<12.4f} "
                  f"{result['test_accuracy']:<12.4f} "
                  f"{result['test_f1']:<12.4f}")

        # Select champion based on test recall (critical for medical diagnosis)
        champion = max(all_results, key=lambda x: x['test_recall'])

        print("\n" + "=" * 60)
        print(f"🏆 CHAMPION MODEL: {champion['model_name']}")
        print("=" * 60)
        print(f"Test Recall (Sensitivity): {champion['test_recall']:.4f}")
        print(f"Test Accuracy: {champion['test_accuracy']:.4f}")
        print(f"Test F1 Score: {champion['test_f1']:.4f}")
        print(f"Best Parameters: {champion['best_params']}")
        print("=" * 60)

        return champion

    @task
    def register_champion_model(champion_info, data):
        """
        Register the champion model to MLflow Model Registry.

        Args:
            champion_info (dict): Information about the champion model
            data (dict): Original preprocessed data
        """
        print("\n" + "=" * 60)
        print("REGISTERING CHAMPION MODEL TO MLFLOW")
        print("=" * 60)

        # Setup MLflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))

        from mlflow.tracking import MlflowClient
        client = MlflowClient()

        experiment_name = "Heart_Disease_GridSearch"
        mlflow.set_experiment(experiment_name)

        # Compare candidate against current Production champion before registering.
        model_registry_name = "Heart_Disease_Champion"
        candidate_recall = float(champion_info['test_recall'])
        production_versions = client.search_model_versions(
            f"name='{model_registry_name}'"
        )

        current_production_recall = None
        for version in production_versions:
            if getattr(version, "current_stage", "") == "Production":
                run_data = client.get_run(version.run_id).data
                metric_recall = run_data.metrics.get("test_recall")
                if metric_recall is not None and (
                    current_production_recall is None
                    or float(metric_recall) > current_production_recall
                ):
                    current_production_recall = float(metric_recall)

        if current_production_recall is not None and candidate_recall <= current_production_recall:
            print("\n" + "=" * 60)
            print("SKIPPING MODEL REGISTRATION")
            print("=" * 60)
            print(f"Candidate recall: {candidate_recall:.4f}")
            print(f"Current production recall: {current_production_recall:.4f}")
            print("Decision: Candidate is not better than current champion")
            print("=" * 60)

            return {
                "champion_model": champion_info['model_name'],
                "registry_name": model_registry_name,
                "test_recall": candidate_recall,
                "current_production_recall": current_production_recall,
                "status": "skipped_not_better"
            }

        # Get the model config and retrain with best params
        model_configs = get_model_configs()
        model_name = champion_info['model_name']

        if model_name not in model_configs:
            raise ValueError(f"Champion model {model_name} not found")

        # Reconstruct model with best parameters
        base_model = model_configs[model_name]['model']

        # Parse best params back from strings
        best_params = {}
        for k, v in champion_info['best_params'].items():
            try:
                # Try to evaluate as Python literal
                best_params[k] = eval(v)
            except:
                best_params[k] = v

        base_model.set_params(**best_params)

        # Retrain on full training data
        X_train = np.array(data['X_train'])
        y_train = np.array(data['y_train'])

        champion_model = base_model.fit(X_train, y_train)

        # Register to MLflow

        with mlflow.start_run(run_name=f"Champion_{model_name}"):
            # Log parameters
            mlflow.log_params(best_params)

            # Log metrics
            mlflow.log_metric("cv_recall", champion_info['cv_score'])
            mlflow.log_metric("test_recall", champion_info['test_recall'])
            mlflow.log_metric("test_accuracy", champion_info['test_accuracy'])
            mlflow.log_metric("test_f1", champion_info['test_f1'])

            # Log model
            input_example = X_train[:5]
            mlflow.sklearn.log_model(
                champion_model,
                artifact_path="model",
                input_example=input_example,
                registered_model_name=model_registry_name
            )

            # Log preprocessing artifacts alongside the model for downstream inference use.
            preprocessing_artifacts = {
                "scaler": data.get("scaler_b64"),
                "imputer": data.get("imputer_b64"),
            }
            for artifact_name, artifact_b64 in preprocessing_artifacts.items():
                if not artifact_b64:
                    continue
                artifact_obj = pickle.loads(base64.b64decode(artifact_b64.encode("utf-8")))
                with tempfile.TemporaryDirectory() as tmp_dir:
                    artifact_tmp_path = os.path.join(tmp_dir, f"{artifact_name}.pkl")
                    with open(artifact_tmp_path, "wb") as artifact_file:
                        pickle.dump(artifact_obj, artifact_file)
                    mlflow.log_artifact(artifact_tmp_path, artifact_path="preprocessing")
                print(f"✓ {artifact_name.capitalize()} artifact logged")

            mlflow.set_tag("model_type", model_name)
            mlflow.set_tag("selection_criteria", "test_recall")

        # Get latest version and promote to production
        model_versions = client.search_model_versions(f"name='{model_registry_name}'")
        if model_versions:
            latest_version = max(int(v.version) for v in model_versions)
            promote_to_production(model_registry_name, latest_version)
            print(f"\n✓ Champion model registered as '{model_registry_name}' version {latest_version}")
            print(f"✓ Promoted to Production stage")

        return {
            "champion_model": model_name,
            "registry_name": model_registry_name,
            "test_recall": champion_info['test_recall'],
            "status": "success"
        }

    # Define task dependencies
    data = load_and_preprocess_data()

    # Run grid searches in parallel
    rf_results = gridsearch_random_forest(data)
    xgb_results = gridsearch_xgboost(data)
    lgbm_results = gridsearch_lightgbm(data)
    mlp_results = gridsearch_mlp(data)

    # Compare and select champion
    champion = compare_and_select_champion(
        rf_results, xgb_results, lgbm_results, mlp_results
    )
    # champion = compare_and_select_champion(
    #     rf_results, xgb_results, mlp_results, svc_results
    # )


    # Register champion model
    register_champion_model(champion, data)


# Instantiate the DAG
heart_disease_gridsearch_pipeline()