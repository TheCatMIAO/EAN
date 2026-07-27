"""
Metrics Module for QSAR Model Evaluation.

This module exposes the maintained regression and classification metrics used by
the main training and evaluation flow.
"""

from src.core.registry import METRICS

# Import all metrics to ensure they are registered
from src.evaluation.metrics.regression import (
    calc_rmse, calc_mae, calc_mse, calc_medae, calc_maxae, calc_r2, calc_pearson
)
from src.evaluation.metrics.classification import (
    calc_accuracy, calc_roc_auc, calc_pr_auc, calc_mcc, calc_f1,
    calc_sensitivity, calc_precision, calc_balanced_accuracy, calc_specificity
)

# Re-export all metric functions
__all__ = [
    # Regression metrics
    'calc_rmse', 'calc_mae', 'calc_mse', 'calc_medae', 'calc_maxae', 'calc_r2', 'calc_pearson',
    # Classification metrics
    'calc_accuracy', 'calc_roc_auc', 'calc_pr_auc', 'calc_mcc', 'calc_f1',
    'calc_sensitivity', 'calc_precision', 'calc_balanced_accuracy', 'calc_specificity',
    # Utility functions
    'get_regression_metrics', 'get_classification_metrics', 'compute_all_regression',
    'compute_all_classification', 'get_all_metrics'
]


def get_regression_metrics():
    """
    Get all registered regression metrics.

    Returns:
        dict: Dictionary mapping metric names to metric functions
              Example: {'rmse': <function>, 'mae': <function>, ...}
    """
    return METRICS.get_all("regression")


def get_classification_metrics():
    """
    Get all registered classification metrics.

    Returns:
        dict: Dictionary mapping metric names to metric functions
              Example: {'accuracy': <function>, 'mcc': <function>, ...}
    """
    return METRICS.get_all("classification")


def get_all_metrics(category=None):
    """
    Get all metrics, optionally filtered by category.

    Args:
        category (str, optional): If specified, only return metrics in this category.
                                  Valid values: 'regression', 'classification', or None

    Returns:
        dict: Dictionary mapping metric names to metric functions
    """
    if category is None:
        return METRICS._module_dict.copy()
    return METRICS.get_all(category)


def compute_all_regression(y_true, y_pred, **kwargs):
    """
    Compute all regression metrics on the given predictions.

    Args:
        y_true: True values
        y_pred: Predicted values
        **kwargs: Additional keyword arguments passed to metric functions

    Returns:
        dict: Dictionary mapping metric names to computed values
              Example: {'rmse': 0.719, 'mae': 0.512, 'r2': 0.856, ...}
    """
    results = {}
    for metric_name, metric_func in get_regression_metrics().items():
        try:
            value = metric_func(y_true=y_true, y_pred=y_pred, **kwargs)
            results[metric_name] = float(value)
        except Exception as e:
            import logging
            logging.warning(f"Failed to compute {metric_name}: {e}")
    return results


def compute_all_classification(y_true, y_pred=None, y_score=None, **kwargs):
    """
    Compute all classification metrics on the given predictions.

    Args:
        y_true: True labels
        y_pred: Predicted labels (required for most metrics)
        y_score: Predicted probabilities/scores (required for some metrics like roc_auc)
        **kwargs: Additional keyword arguments passed to metric functions

    Returns:
        dict: Dictionary mapping metric names to computed values
              Example: {'accuracy': 0.85, 'mcc': 0.72, ...}
    """
    results = {}
    for metric_name, metric_func in get_classification_metrics().items():
        try:
            if metric_name in ['roc_auc', 'pr_auc']:
                if y_score is None:
                    import logging
                    logging.warning(f"Skipping {metric_name}: requires y_score")
                    continue
                value = metric_func(y_true=y_true, y_score=y_score, **kwargs)
            else:
                if y_pred is None:
                    import logging
                    logging.warning(f"Skipping {metric_name}: requires y_pred")
                    continue
                value = metric_func(y_true=y_true, y_pred=y_pred, **kwargs)
            results[metric_name] = float(value)
        except Exception as e:
            import logging
            logging.warning(f"Failed to compute {metric_name}: {e}")
    return results
