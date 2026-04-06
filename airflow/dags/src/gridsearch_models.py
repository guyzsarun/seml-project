"""
Grid Search Models Configuration
Defines models and their hyperparameter grids for grid search
"""

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def get_model_configs():
    """
    Returns model configurations with their parameter grids.
    Each model has a medium-sized grid optimized for ~45-60 min runtime.

    Returns:
        dict: Dictionary of model configurations
              {model_name: {'model': sklearn_model, 'param_grid': dict}}
    """
    configs = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, n_jobs=-1),
            'param_grid': {
                'n_estimators': [10, 18, 50, 100],
                'max_depth': [8, 12, 16, None],
                'min_samples_split': [2, 20, 31],
                'min_samples_leaf': [1, 2, 4]
            }
        },

        'XGBoost': {
            'model': XGBClassifier(random_state=42, eval_metric='logloss'),
            'param_grid': {
                'n_estimators': [50, 100, 200, 329],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 5],
                'subsample': [0.2448, 0.5, 0.8, 1.0],
                'max_bin': [100, 202, 256]
            }
        },

        'LightGBM': {
            'model': LGBMClassifier(random_state=42, force_row_wise=True, verbose=-1),
            'param_grid': {
                'n_estimators': [30],
                'learning_rate': [0.05],
                'max_depth': [3],
                'num_leaves': [7],
                'min_child_samples': [3],
                'colsample_bytree': [0.5],
                'max_bin': [90]
            }
        },

        'MLP Neural Network': {
            'model': MLPClassifier(random_state=42, max_iter=1000),
            'param_grid': {
                'hidden_layer_sizes': [(50,), (63,), (100,), (3, 63), (50, 50)],
                'activation': ['relu', 'tanh'],
                'solver': ['adam', 'sgd'],
                'alpha': [0.0001, 0.00041, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
    }

    return configs


def get_quick_model_configs():
    """
    Returns quick model configurations for testing (smaller grids).

    Returns:
        dict: Dictionary of model configurations with smaller param grids
    """
    configs = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, n_jobs=-1),
            'param_grid': {
                'n_estimators': [18, 50],
                'max_depth': [12, None],
                'min_samples_split': [2, 31]
            }
        },

        'XGBoost': {
            'model': XGBClassifier(random_state=42, eval_metric='logloss'),
            'param_grid': {
                'n_estimators': [100, 329],
                'learning_rate': [0.05, 0.1],
                'max_depth': [3, 5]
            }
        }
    }

    return configs


def get_extensive_model_configs():
    """
    Returns extensive model configurations for thorough search (large grids).
    WARNING: This will take 2-3 hours to complete.

    Returns:
        dict: Dictionary of model configurations with large param grids
    """
    configs = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, n_jobs=-1),
            'param_grid': {
                'n_estimators': [10, 18, 50, 100, 200],
                'max_depth': [5, 8, 12, 16, 20, None],
                'min_samples_split': [2, 5, 10, 20, 31],
                'min_samples_leaf': [1, 2, 4, 8],
                'max_features': ['sqrt', 'log2', None]
            }
        },

        'XGBoost': {
            'model': XGBClassifier(random_state=42, eval_metric='logloss'),
            'param_grid': {
                'n_estimators': [50, 100, 200, 329, 500],
                'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                'max_depth': [3, 5, 7, 9],
                'subsample': [0.24, 0.5, 0.7, 0.8, 1.0],
                'colsample_bytree': [0.5, 0.7, 0.8, 1.0],
                'max_bin': [100, 150, 202, 256],
                'min_child_weight': [1, 3, 5]
            }
        },

        'LightGBM': {
            'model': LGBMClassifier(random_state=42, force_row_wise=True, verbose=-1),
            'param_grid': {
                'n_estimators': [30, 40, 80, 120, 200],
                'learning_rate': [0.01, 0.05, 0.1, 0.141, 0.2],
                'max_depth': [3, 5, 7, 10, -1],
                'num_leaves': [7, 8, 15, 31, 63],
                'min_child_samples': [3, 10, 20, 30],
                'colsample_bytree': [0.5, 0.7, 0.83, 1.0],
                'subsample': [0.5, 0.7, 0.8, 1.0],
                'max_bin': [90, 180, 255]
            }
        },

        'MLP Neural Network': {
            'model': MLPClassifier(random_state=42, max_iter=1000),
            'param_grid': {
                'hidden_layer_sizes': [(50,), (63,), (100,), (3, 63), (50, 50), (100, 50)],
                'activation': ['relu', 'tanh', 'logistic'],
                'solver': ['adam', 'sgd'],
                'alpha': [0.0001, 0.00041, 0.001, 0.01, 0.1],
                'learning_rate': ['constant', 'invscaling', 'adaptive'],
                'batch_size': ['auto', 32, 64]
            }
        }
    }

    return configs