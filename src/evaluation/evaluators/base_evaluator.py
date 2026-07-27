"""
BaseEvaluator: Base class for all independent evaluators.

Provides common interface and utilities for loading predictions and computing metrics.
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any, Union, Optional
import logging

logger = logging.getLogger(__name__)


class BaseEvaluator:
    """
    Base class for all independent evaluators.

    This class provides:
    - Common interface for loading predictions
    - Common interface for loading configuration
    - Common methods for saving metrics
    - Template method for evaluation

    Subclasses must implement the evaluate() method.

    Class metadata used by the framework:
    - ``requires_pair_table``: True if the evaluator needs a precomputed
      pair-table CSV. The runner inspects this attribute to decide whether
      to generate one before evaluation runs. Defaults to False; pair-level
      evaluators (pair_*, mol_ac_regression) override to True.
    """

    # Framework metadata — see class docstring
    requires_pair_table: bool = False

    def __init__(
        self,
        predictions_path: Union[str, Path],
        config_path: Optional[Union[str, Path]] = None
    ):
        """
        Initialize the evaluator.

        Args:
            predictions_path: Path to molecule_predictions.csv
            config_path: Optional path to config.yaml (for evaluation parameters)
        """
        self.predictions_path = Path(predictions_path)
        self.config_path = Path(config_path) if config_path else None

        # Load predictions
        self.predictions_df = self._load_predictions(self.predictions_path)

        # Load config if provided
        self.config = self._load_config(self.config_path) if self.config_path else {}

        logger.info(f"Initialized {self.__class__.__name__} with {len(self.predictions_df)} predictions")

    def _load_predictions(self, predictions_path: Path) -> pd.DataFrame:
        """
        Load molecule predictions from CSV.

        Args:
            predictions_path: Path to predictions CSV

        Returns:
            DataFrame with columns: mol_id, smiles, true_value, predicted_value, subset
        """
        if not predictions_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

        df = pd.read_csv(predictions_path)
        logger.info(f"Loaded {len(df)} predictions from {predictions_path}")

        # Validate required columns
        required_cols = ['mol_id', 'smiles', 'true_value', 'predicted_value', 'subset']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        return df

    def _load_config(self, config_path: Path) -> Dict[str, Any]:
        """
        Load configuration from YAML or JSON.

        Args:
            config_path: Path to config file

        Returns:
            Configuration dictionary
        """
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}")
            return {}

        # Try YAML first, then JSON
        try:
            import yaml
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except ImportError:
            pass

        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load config: {e}")
            return {}

    def evaluate(self) -> Dict[str, float]:
        """
        Compute and return metrics.

        This method must be implemented by subclasses.

        Returns:
            Dictionary mapping metric names to values
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement evaluate()")

    def save_metrics(self, metrics: Dict[str, float], output_path: Union[str, Path]) -> None:
        """
        Save metrics to JSON file.

        Args:
            metrics: Dictionary of metrics
            output_path: Path to save metrics JSON
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Saved metrics to {output_path}")

    def _filter_subset(self, subset: str) -> pd.DataFrame:
        """
        Filter predictions to specific subset.

        Args:
            subset: One of 'train', 'valid', 'test'

        Returns:
            Filtered DataFrame
        """
        if subset not in self.predictions_df['subset'].values:
            logger.info(f"Subset '{subset}' not found in predictions, skipping")
            return pd.DataFrame()

        return self.predictions_df[self.predictions_df['subset'] == subset].copy()

    def _get_test_predictions(self) -> pd.DataFrame:
        """
        Get test set predictions.

        Returns:
            DataFrame with test set predictions
        """
        return self._filter_subset('test')
