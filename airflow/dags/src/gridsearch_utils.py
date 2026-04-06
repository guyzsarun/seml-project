"""
Grid Search Utilities
Contains functions for executing grid search and logging results to MLflow
"""

import numpy as np
import mlflow
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, classification_report, make_scorer)


def perform_grid_search(model, param_grid, X_train, y_train, model_name,
                       cv=5, scoring='recall', n_jobs=-1):
    """
    Perform grid search with cross-validation for a given model.

    Args:
        model: Sklearn-compatible model instance
        param_grid (dict): Dictionary of parameters to search
        X_train (np.array): Training features
        y_train (np.array): Training labels
        model_name (str): Name of the model for logging
        cv (int): Number of cross-validation folds (default: 5)
        scoring (str): Scoring metric for optimization (default: 'recall')
        n_jobs (int): Number of parallel jobs (default: -1, use all cores)

    Returns:
        dict: Results dictionary containing best model, params, and scores
    """
    print(f"\n{'='*60}")
    print(f"Starting Grid Search for {model_name}")
    print(f"{'='*60}")
    print(f"Parameter Grid Size: {np.prod([len(v) for v in param_grid.values()])} combinations")
    print(f"Cross-Validation Folds: {cv}")
    print(f"Optimization Metric: {scoring}")

    # Create GridSearchCV object
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=1,
        return_train_score=True
    )

    # Fit the grid search
    grid_search.fit(X_train, y_train)

    # Extract results
    results = {
        'model_name': model_name,
        'best_estimator': grid_search.best_estimator_,
        'best_params': grid_search.best_params_,
        'best_cv_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
        'total_fits': len(grid_search.cv_results_['mean_test_score'])
    }

    print(f"\nGrid Search Complete for {model_name}!")
    print(f"Best CV Score ({scoring}): {results['best_cv_score']:.4f}")
    print(f"Best Parameters: {results['best_params']}")
    print(f"{'='*60}\n")

    return results


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test set with multiple metrics.

    Args:
        model: Trained model
        X_test (np.array): Test features
        y_test (np.array): Test labels

    Returns:
        dict: Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)

    metrics = {
        'test_accuracy': accuracy_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred, zero_division=0),
        'test_recall': recall_score(y_test, y_pred, zero_division=0),
        'test_f1': f1_score(y_test, y_pred, zero_division=0)
    }

    return metrics


def log_to_mlflow(model_name, best_estimator, best_params, cv_score,
                 test_metrics, X_train, run_name=None):
    """
    Log grid search results to MLflow.

    Args:
        model_name (str): Name of the model
        best_estimator: Best model from grid search
        best_params (dict): Best hyperparameters
        cv_score (float): Best cross-validation score
        test_metrics (dict): Test set evaluation metrics
        X_train (np.array): Training data for input example
        run_name (str): Optional custom run name
    """
    run_name = run_name or f"GridSearch_{model_name}"

    with mlflow.start_run(run_name=run_name, nested=True):
        # Log parameters
        mlflow.log_params(best_params)

        # Log CV score
        mlflow.log_metric("cv_score", cv_score)

        # Log test metrics
        for metric_name, metric_value in test_metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # Log model
        input_example = X_train[:5] if len(X_train) > 5 else X_train
        mlflow.sklearn.log_model(
            best_estimator,
            artifact_path="model",
            input_example=input_example
        )

        # Log model summary
        mlflow.set_tag("model_type", model_name)
        mlflow.set_tag("optimization_metric", "recall")

        print(f"✓ Logged {model_name} to MLflow")


def run_gridsearch_pipeline(model_name, model, param_grid, X_train, y_train,
                            X_test, y_test, cv=5, scoring='recall'):
    """
    Complete pipeline: grid search + evaluation + MLflow logging.

    Args:
        model_name (str): Name of the model
        model: Sklearn model instance
        param_grid (dict): Parameter grid for search
        X_train, y_train: Training data
        X_test, y_test: Test data
        cv (int): Number of CV folds
        scoring (str): Optimization metric

    Returns:
        dict: Complete results including model, params, and metrics
    """
    # 1. Perform grid search
    gs_results = perform_grid_search(
        model=model,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        model_name=model_name,
        cv=cv,
        scoring=scoring
    )

    # 2. Evaluate on test set
    test_metrics = evaluate_model(
        model=gs_results['best_estimator'],
        X_test=X_test,
        y_test=y_test
    )

    # 3. Log to MLflow
    log_to_mlflow(
        model_name=model_name,
        best_estimator=gs_results['best_estimator'],
        best_params=gs_results['best_params'],
        cv_score=gs_results['best_cv_score'],
        test_metrics=test_metrics,
        X_train=X_train
    )

    # 4. Compile final results
    final_results = {
        'model_name': model_name,
        'best_params': gs_results['best_params'],
        'cv_score': gs_results['best_cv_score'],
        'test_accuracy': test_metrics['test_accuracy'],
        'test_precision': test_metrics['test_precision'],
        'test_recall': test_metrics['test_recall'],
        'test_f1': test_metrics['test_f1'],
        'total_combinations_tested': gs_results['total_fits']
    }

    return final_results