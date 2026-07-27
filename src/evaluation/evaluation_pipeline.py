"""Build and run molecule-level evaluators from an experiment configuration."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Build evaluators from config, run them, and save unified metrics."""

    def __init__(
        self,
        experiment_dir: Union[str, Path],
        config: Dict[str, Any],
        predictions_file: str = 'molecule_predictions.csv',
    ):
        self.experiment_dir = Path(experiment_dir)
        self.config = config

        self.predictions_path = self.experiment_dir / predictions_file
        if not self.predictions_path.exists():
            self.predictions_path = self.experiment_dir / 'predictions' / predictions_file

        self.config_path = self.experiment_dir / 'config.yaml'

        if not self.predictions_path.exists():
            raise FileNotFoundError(f'Predictions file not found: {self.predictions_path}')

        logger.info('Using predictions from: %s', self.predictions_path)

        self.evaluators = self._build_evaluators()

    def _build_evaluators(self) -> List:
        from src.evaluation.evaluators import MolStandardEvaluator

        evaluator_classes = {
            'mol_standard': MolStandardEvaluator,
        }

        evaluators = []
        for eval_config in self.config.get('evaluators', []):
            eval_type = eval_config.get('type')
            if not eval_config.get('enabled', True):
                continue
            is_optional = bool(eval_config.get('optional', False))
            if eval_type not in evaluator_classes:
                msg = f'Unknown evaluator type: {eval_type}'
                if is_optional:
                    logger.warning('%s (skipping — optional)', msg)
                    continue
                raise KeyError(msg)

            params = dict(eval_config.get('params', {}))
            params.setdefault('predictions_path', str(self.predictions_path))
            params.setdefault('config_path', str(self.config_path) if self.config_path.exists() else None)

            try:
                evaluator = evaluator_classes[eval_type](**params)
                evaluator._optional = is_optional
                evaluators.append(evaluator)
                logger.info('Built evaluator: %s', eval_type)
            except Exception as exc:
                if is_optional:
                    logger.error('Failed to build evaluator %s (optional, skipping): %s', eval_type, exc)
                    continue
                raise

        return evaluators

    def run_all(self) -> Dict[str, Dict]:
        category_map = {
            'MolStandardEvaluator': 'standard',
        }

        all_metrics = {}
        for evaluator in self.evaluators:
            try:
                metrics = evaluator.evaluate()
                category = category_map.get(
                    evaluator.__class__.__name__,
                    evaluator.__class__.__name__.replace('Evaluator', '').lower(),
                )
                all_metrics[category] = metrics
                logger.info('Completed evaluation: %s', category)
            except Exception as exc:
                if getattr(evaluator, '_optional', False):
                    logger.error('Error running %s (optional, skipping): %s', evaluator.__class__.__name__, exc)
                    continue
                raise

        return all_metrics

    def save_metrics(self, metrics: Dict[str, Dict], output_path: Optional[Union[str, Path]] = None):
        if output_path is None:
            output_path = self.experiment_dir / 'metrics.json'

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info('Saved metrics to %s', output_path)

    def run_and_save(self, output_path: Optional[Union[str, Path]] = None) -> Dict[str, Dict]:
        metrics = self.run_all()
        self.save_metrics(metrics, output_path)
        return metrics
