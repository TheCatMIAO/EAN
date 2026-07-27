"""
MolStandardEvaluator: Evaluates standard regression metrics on individual molecules.

This evaluator operates at the MOLECULAR LEVEL, working with individual molecules
to compute basic regression metrics (RMSE, MAE, R², Pearson) on test set predictions.

**Operating Level**: Molecular (individual molecules)
**Subsets**: train, valid, test
**Metrics**: RMSE, MAE, R², Pearson
"""

import numpy as np
from typing import Dict, List, Union
from pathlib import Path
import logging

from src.evaluation.evaluators.base_evaluator import BaseEvaluator
from src.core.registry import METRICS

# Import metrics to ensure they are registered
import src.evaluation.metrics.regression  # noqa: F401
import src.evaluation.metrics.classification  # noqa: F401

logger = logging.getLogger(__name__)
SCORE_BASED_METRICS = {'roc_auc', 'pr_auc'}


class MolStandardEvaluator(BaseEvaluator):
    """
    Evaluates standard regression metrics on individual molecules at molecular level.

    **Operating Level**: Molecular (individual molecules)
    **Subsets**: train, valid, test (standard data splits)

    Metrics computed:
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - R² (R-squared)
    - Pearson correlation coefficient

    This evaluator works on the full test set, providing baseline regression performance
    on individual molecules (not on molecule pairs).

    Example:
        evaluator = MolStandardEvaluator(predictions_path="path/to/predictions.csv")
        results = evaluator.evaluate()
        # Returns: {'test_rmse': 0.719, 'test_mae': 0.512, ...}
    """

    def __init__(
        self,
        predictions_path: Union[str, Path],
        config_path: Union[str, Path] = None,
        metrics: Union[List[str], str] = None,
        subsets: List[str] = None
    ):
        """
        Initialize the molecular standard evaluator.

        Args:
            predictions_path: Path to molecule_predictions.csv
            config_path: Optional path to config.yaml
            metrics: List of metrics to compute, or "all" to use all regression metrics
                    (default: ['rmse', 'mae', 'r2', 'pearson'])
            subsets: List of subsets to evaluate (default: ['test'])
        """
        super().__init__(predictions_path, config_path)

        # Handle metrics parameter
        if metrics is None:
            self.metrics = ['rmse', 'mae', 'r2', 'pearson']
        elif isinstance(metrics, str) and metrics.lower() == 'all':
            # Use all registered regression metrics
            self.metrics = list(METRICS.get_all("regression").keys())
            logger.info(f"Using all regression metrics: {self.metrics}")
        else:
            self.metrics = metrics

        self.subsets = subsets or ['test']

        logger.info(f"Initialized MolStandardEvaluator (molecular level) with metrics: {self.metrics}")

    def evaluate(self) -> Dict[str, float]:
        """
        Compute standard regression metrics on individual molecules.

        Returns:
            Dictionary mapping metric names to values
            Format: {subset}_{metric}: value (e.g., "test_rmse": 0.719)
        """
        results = {}

        for subset in self.subsets:
            # Filter predictions for this subset
            subset_df = self._filter_subset(subset)

            if len(subset_df) == 0:
                logger.warning(f"No predictions found for subset '{subset}'")
                continue

            # Extract true and predicted values
            y_true = subset_df['true_value'].values
            y_pred = subset_df['predicted_value'].values
            y_score = None
            if 'predicted_score' in subset_df.columns:
                score_series = subset_df['predicted_score']
                if score_series.notna().any():
                    y_score = score_series.values

            # Compute each metric
            for metric_name in self.metrics:
                try:
                    # Get metric function from registry
                    metric_func = METRICS.get(metric_name)

                    # Compute metric
                    kwargs = {'y_true': y_true, 'y_pred': y_pred}
                    if metric_name in SCORE_BASED_METRICS:
                        kwargs['y_score'] = y_score
                    value = metric_func(**kwargs)

                    # Store with subset prefix
                    key = f"{subset}_{metric_name}"
                    results[key] = float(value)
                    logger.info(f"{subset} {metric_name}: {value:.4f}")

                except KeyError:
                    logger.warning(f"Unknown metric: {metric_name}, skipping")
                except Exception as e:
                    logger.error(f"Error computing {metric_name} for {subset}: {e}")

            results[f'n_{subset}_samples'] = int(len(subset_df))

        # Keep the historical metadata key when test metrics are present.
        if 'test' in self.subsets:
            results['n_test_samples'] = len(self._get_test_predictions())

        return results

    def get_predictions(self, subset: str = 'test') -> Dict[str, np.ndarray]:
        """
        Get predictions for a specific subset.

        Args:
            subset: One of 'train', 'valid', 'test'

        Returns:
            Dictionary with 'y_true' and 'y_pred' arrays
        """
        subset_df = self._filter_subset(subset)

        if len(subset_df) == 0:
            logger.warning(f"No predictions found for subset '{subset}'")
            return {'y_true': np.array([]), 'y_pred': np.array([])}

        return {
            'y_true': subset_df['true_value'].values,
            'y_pred': subset_df['predicted_value'].values,
            'mol_ids': subset_df['mol_id'].values
        }
