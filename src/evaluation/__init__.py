"""Molecule-level evaluation metrics for molecular property prediction."""

# Core registry
from src.core.registry import METRICS

# Convenience functions for standard regression / classification metrics
from src.evaluation.metrics import (
    get_regression_metrics,
    get_classification_metrics,
    compute_all_regression,
    compute_all_classification,
)

__all__ = [
    'METRICS',
    'get_regression_metrics',
    'get_classification_metrics',
    'compute_all_regression',
    'compute_all_classification',
]
