"""
Regression Metrics for QSAR models.

All regression metrics are registered in the METRICS registry with category="regression".
"""

import numpy as np
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

from src.core.registry import METRICS


# =========================================================

# =========================================================


@METRICS.register("rmse", category="regression")
def calc_rmse(y_true, y_pred, **kwargs):
    """Root Mean Squared Error"""
    return sqrt(mean_squared_error(y_true, y_pred))


@METRICS.register("mae", category="regression")
def calc_mae(y_true, y_pred, **kwargs):
    """Mean Absolute Error"""
    return mean_absolute_error(y_true, y_pred)


@METRICS.register("mse", category="regression")
def calc_mse(y_true, y_pred, **kwargs):
    """Mean Squared Error"""
    return mean_squared_error(y_true, y_pred)


@METRICS.register("medae", category="regression")
def calc_medae(y_true, y_pred, **kwargs):
    """Median Absolute Error"""
    return np.median(np.abs(y_true - y_pred))


@METRICS.register("maxae", category="regression")
def calc_maxae(y_true, y_pred, **kwargs):
    """Maximum Absolute Error"""
    return np.max(np.abs(y_true - y_pred))


@METRICS.register("r2", category="regression")
def calc_r2(y_true, y_pred, **kwargs):
    """R-squared (coefficient of determination)"""
    return r2_score(y_true, y_pred)


@METRICS.register("pearson", category="regression")
def calc_pearson(y_true, y_pred, **kwargs):
    """Pearson correlation coefficient"""

    val, _ = pearsonr(y_true, y_pred)
    return val
