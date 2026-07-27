"""
Classification Metrics for QSAR models.

All classification metrics are registered in the METRICS registry with category="classification".
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, matthews_corrcoef,
    precision_recall_curve, auc, recall_score, precision_score
)

from src.core.registry import METRICS


# =========================================================

# =========================================================


@METRICS.register("accuracy", category="classification")
def calc_accuracy(y_true, y_pred, **kwargs):
    """Accuracy Score"""
    return accuracy_score(y_true, y_pred)


@METRICS.register("roc_auc", category="classification")
def calc_roc_auc(y_true, y_score=None, **kwargs):
    """ROC-AUC Score (Requires probabilities in y_score)"""
    if y_score is None:
        raise ValueError("Metric 'roc_auc' requires 'y_score' (probabilities), but got None.")



    if len(y_score.shape) > 1 and y_score.shape[1] == 2:
        y_score = y_score[:, 1]

    return roc_auc_score(y_true, y_score)


@METRICS.register("pr_auc", category="classification")
def calc_pr_auc(y_true, y_score=None, **kwargs):
    """Area Under Precision-Recall Curve"""
    if y_score is None:
        raise ValueError("Metric 'pr_auc' requires 'y_score' (probabilities).")

    if len(y_score.shape) > 1 and y_score.shape[1] == 2:
        y_score = y_score[:, 1]

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return auc(recall, precision)


@METRICS.register("mcc", category="classification")
def calc_mcc(y_true, y_pred, **kwargs):
    """Matthews Correlation Coefficient"""
    return matthews_corrcoef(y_true, y_pred)


@METRICS.register("f1", category="classification")
def calc_f1(y_true, y_pred, **kwargs):
    """F1 Score (Binary)"""
    return f1_score(y_true, y_pred)


# =========================================================

# =========================================================
@METRICS.register("sensitivity", category="classification")
def calc_sensitivity(y_true, y_pred, **kwargs):
    """Sensitivity (True Positive Rate / Recall)"""

    return recall_score(y_true, y_pred, pos_label=True)


@METRICS.register("precision", category="classification")
def calc_precision(y_true, y_pred, **kwargs):
    """Precision Score"""

    return precision_score(y_true, y_pred, pos_label=True)


@METRICS.register("balanced_accuracy", category="classification")
def calc_balanced_accuracy(y_true, y_pred, **kwargs):
    """Balanced Accuracy Score - Average of recall scores per class"""
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y_true, y_pred)


@METRICS.register("specificity", category="classification")
def calc_specificity(y_true, y_pred, **kwargs):
    """Specificity (True Negative Rate) - TN / (TN + FP)"""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.ndim == 2 and cm.shape == (2, 2):
        # Binary classification
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        # Multiclass: compute average specificity
        specificities = []
        n_classes = cm.shape[0]
        for i in range(n_classes):
            tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
            fp = cm[:, i].sum() - cm[i, i]
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            specificities.append(spec)
        return np.mean(specificities)
