"""Main entry point for molecular property prediction experiments.

This module provides a callable `run_experiment()` function and a command-line
entry point for one released YAML configuration.
"""

import argparse
import logging
import random
import sys
import traceback
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

# Core registry and utilities
from src.core.registry import DATASETS, FEATURIZERS, METRICS, MODELS, SPLITTERS, TRAINERS
from src.utils.artifact import ArtifactManager

# Component discovery and runtime configuration
from src.core.component_discovery import ComponentDiscovery
from src.evaluation.evaluation_pipeline import EvaluationPipeline
from src.core.parameter_injection import ParameterInjector

discovery = ComponentDiscovery("src")
component_counts = discovery.discover_all()


def resolve_experiment_seed(config: Dict[str, Any]):
    """Resolve the experiment-level random seed from config.

    Looks at top-level ``seed`` first, then trainer/model/splitter/featurizer
    params in that order. Returns None if no seed is configured anywhere.
    """
    if 'seed' in config:
        return config['seed']

    for section in ('trainer', 'model', 'splitter', 'featurizer'):
        params = config.get(section, {}).get('params') or {}
        for key in ('seed', 'random_state'):
            if params.get(key) is not None:
                return params[key]

    return None


def propagate_experiment_seed(config: Dict[str, Any], seed: int) -> None:
    """Mutate ``config`` so the experiment seed becomes the default for every
    subcomponent that doesn't already specify one. Keeps explicit overrides
    intact — only fills in missing values.

    Each subcomponent gets the seed under whichever key it natively understands:
    - splitter / trainer: ``seed``
    - model: both ``seed`` and ``random_state`` (sklearn estimators read
      ``random_state``, torch models read ``seed``)
    - featurizer: deliberately *not* propagated because most released
      featurizers are stateless. Featurizers that require a seed must declare
      it explicitly under ``featurizer.params.seed``.
    """
    for section in ('splitter', 'trainer'):
        sec_cfg = config.get(section)
        if not isinstance(sec_cfg, dict):
            continue
        params = sec_cfg.setdefault('params', {}) or {}
        sec_cfg['params'] = params
        params.setdefault('seed', seed)

    model_cfg = config.get('model')
    if isinstance(model_cfg, dict):
        params = model_cfg.setdefault('params', {}) or {}
        model_cfg['params'] = params
        params.setdefault('seed', seed)
        params.setdefault('random_state', seed)


def set_global_seed(seed: int, logger=None):
    """Set Python, NumPy and PyTorch seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception as exc:
        if logger is not None:
            logger.warning(f"Failed to fully set PyTorch seed: {exc}")

    if logger is not None:
        logger.info(f"Global random seed set to {seed}")

def validate_config(config: Dict[str, Any]) -> None:
    required_keys = ['dataset', 'featurizer', 'model', 'trainer', 'splitter']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: '{key}'")

    dataset_config = config['dataset']
    if 'type' not in dataset_config:
        raise ValueError("Dataset config must specify 'type'")
    if 'params' not in dataset_config:
        raise ValueError("Dataset config must specify 'params'")

    if 'path' in dataset_config['params']:
        path = Path(dataset_config['params']['path'])
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {path}")

    if 'type' not in config['featurizer']:
        raise ValueError("Featurizer config must specify 'type'")

    if 'type' not in config['model']:
        raise ValueError("Model config must specify 'type'")

    trainer_config = config['trainer']
    if 'type' not in trainer_config:
        raise ValueError("Trainer config must specify 'type'")


def _evaluator_class_map() -> Dict[str, type]:
    """Return the released molecule-level evaluator classes."""
    from src.evaluation.evaluators import MolStandardEvaluator
    return {
        'mol_standard': MolStandardEvaluator,
    }


def build_standard_evaluator(config: Dict[str, Any]):
    """Build the callable metric evaluator used during trainer-side reporting."""
    metric_names = None
    task_type = str(config.get('dataset', {}).get('params', {}).get('task_type', 'regression')).lower()
    default_metric_names = (
        ['accuracy', 'f1', 'mcc', 'balanced_accuracy']
        if task_type == 'classification'
        else ['rmse', 'r2']
    )

    for evaluator_cfg in config.get('evaluators', []):
        if not isinstance(evaluator_cfg, dict):
            continue
        if not evaluator_cfg.get('enabled', True):
            continue
        if evaluator_cfg.get('type') == 'mol_standard':
            metric_names = evaluator_cfg.get('params', {}).get('metrics', default_metric_names)
            break

    if metric_names is None:
        return None

    if isinstance(metric_names, str):
        if metric_names.lower() == 'all':
            category = 'classification' if task_type == 'classification' else 'regression'
            metric_names = list(METRICS.get_all(category).keys())
        else:
            metric_names = [metric_names]

    class StandardEvaluator:
        def __init__(self, metric_names):
            self.metric_funcs = {}
            for name in metric_names:
                try:
                    self.metric_funcs[name] = METRICS.get(name)
                except KeyError:
                    logging.getLogger(__name__).warning("Metric '%s' not found in registry, skipping", name)

        def __call__(self, y_true, y_pred, y_score=None):
            results = {}
            for name, func in self.metric_funcs.items():
                try:
                    results[name] = float(func(y_true=y_true, y_pred=y_pred, y_score=y_score))
                except Exception as exc:
                    logging.getLogger(__name__).warning("Metric '%s' skipped during trainer-side evaluation: %s", name, exc)
            return results

    return StandardEvaluator(metric_names)


def run_post_training_evaluation(config: Dict[str, Any], artifact: ArtifactManager):
    evaluator_configs = [cfg for cfg in config.get('evaluators', []) if cfg.get('enabled', True)]
    if not evaluator_configs:
        return None

    pipeline = EvaluationPipeline(artifact.exp_dir, config)
    return pipeline.run_and_save()


def run_experiment(config: Dict[str, Any]):
    """Execute one molecular property prediction experiment.

    Args:
        config: Configuration dictionary containing dataset, featurizer,
                model, trainer, and evaluation settings.

    Raises:
        Exception: If any stage fails. Error is logged to artifact.logger.
    """

    validate_config(config)

    # 1. Initialize artifact manager
    exp_name = config.get('experiment_name', 'default_exp')
    output_dir = config.get('output_dir', 'results')
    shared_timestamp = config.get('shared_timestamp', None)
    artifact = ArtifactManager(exp_name, base_dir=output_dir, timestamp=shared_timestamp)

    # Save configuration
    artifact.save_config(config)
    logger = artifact.logger

    logger.info(f"Starting Experiment: {exp_name}")

    experiment_seed = resolve_experiment_seed(config)
    if experiment_seed is not None:
        experiment_seed = int(experiment_seed)
        set_global_seed(experiment_seed, logger=logger)
        propagate_experiment_seed(config, experiment_seed)

    try:
        # 2. Load data
        logger.info(">>> Stage 1: Loading Data...")
        dataset_loader = DATASETS.build(config['dataset'])
        records = dataset_loader.load()
        logger.info(f"Loaded {len(records)} records.")

        # 3. Split data BEFORE featurizing — stateful featurizers (e.g. PDV's
        # MinMax normalization) must only fit on train, otherwise they leak
        # valid/test statistics into the training pipeline.
        logger.info(">>> Stage 2: Splitting Data...")
        splitter_config = config['splitter'].copy()
        if 'params' in splitter_config:
            splitter_config['params'] = {
                k: v
                for k, v in splitter_config['params'].items() if k not in
                ['mmp_csv_path', 'base_splitter', 'base_splitter_params', 'mmp_map_path', 'smiles_col', 'mol_id_col']
            }

        splitter = SPLITTERS.build(splitter_config)
        train_set, valid_set, test_set = splitter.split(records)
        logger.info(f"Split sizes - Train: {len(train_set)}, Valid: {len(valid_set)}, Test: {len(test_set)}")

        # 4. Featurization with acceleration support.
        # Order matters: fit/transform on train first so any internal `fit` runs
        # there; valid and test then go through the inference branch using
        # train-fitted statistics. Stateless featurizers behave identically.
        logger.info(">>> Stage 3: Featurizing...")
        acceleration_config = config.get('acceleration', {})
        if acceleration_config.get('enabled', False):
            logger.info(f"Acceleration enabled: GPU={acceleration_config.get('use_gpu')}, "
                       f"Device={acceleration_config.get('gpu_device')}, "
                       f"n_jobs={acceleration_config.get('n_jobs')}")
        featurizer = FEATURIZERS.build(config['featurizer'], acceleration_config=acceleration_config)
        train_set = featurizer(train_set)
        valid_set = featurizer(valid_set) if valid_set else valid_set
        test_set = featurizer(test_set) if test_set else test_set

        if not train_set:
            raise ValueError("No valid records after featurization. Check your data and featurizer configuration.")

        # Auto-detect input dimension from train-fitted records
        input_dim = ParameterInjector.detect_input_dim(train_set)
        logger.info(f"Auto-detected input dimension: {input_dim}")
        logger.info(f"Featurized split sizes - Train: {len(train_set)}, "
                    f"Valid: {len(valid_set)}, Test: {len(test_set)}")

        # 5. Build model with intelligent parameter injection
        logger.info(">>> Stage 4: Building Model...")
        model_cfg = config['model'].copy()
        if 'params' not in model_cfg:
            model_cfg['params'] = {}

        # Get model class for parameter injection
        model_cls = MODELS.get(model_cfg['type'])

        # Setup runtime context for intelligent injection
        runtime_context = {'input_dim': input_dim, 'task_type': ParameterInjector.detect_task_type(config)}

        # Use intelligent parameter injection
        injector = ParameterInjector(config, runtime_context)
        model_cfg['params'] = injector.inject_parameters(model_cls, model_cfg['params'])

        model = MODELS.build(model_cfg)

        # 6. Build trainer-side standard evaluator
        logger.info(">>> Stage 5: Preparing Trainer Metrics...")
        standard_evaluator = build_standard_evaluator(config)

        # 7. Train
        logger.info(">>> Stage 6: Training...")
        trainer_cfg = config.get('trainer', {'type': 'MLTrainer'})
        trainer_runtime_config = dict(trainer_cfg)
        trainer_runtime_config['params'] = trainer_cfg.get('params') or {}
        trainer_runtime_config.setdefault('task_type', runtime_context['task_type'])
        trainer_runtime_config.setdefault('experiment_name', exp_name)
        # Keep the complete experiment config available for downstream artifact
        # writing (for example molecule_predictions.csv metadata extraction)
        # while preserving the trainer-local keys expected by existing trainers.
        trainer_runtime_config['full_config'] = config

        trainer_config = {
            'type': trainer_cfg['type'],
            'params': {
                'model': model,
                'config': trainer_runtime_config,
                'artifact_manager': artifact,
                'evaluator': standard_evaluator
            }
        }

        trainer = TRAINERS.build(trainer_config)
        training_metrics = trainer.run(train_set, valid_set, test_set)

        # 8. Run the optional molecule-level evaluation pipeline.
        logger.info(">>> Stage 7: Running Evaluation Pipeline...")
        evaluation_metrics = run_post_training_evaluation(config, artifact)

        final_metrics = evaluation_metrics if evaluation_metrics is not None else training_metrics

        logger.info(">>> Experiment Finished Successfully.")
        logger.info(f"Final Metrics: {final_metrics}")
        print(f"Experiment {exp_name} finished successfully in {artifact.exp_dir}")

        return final_metrics, artifact

    except Exception as e:
        logger.error(f"Experiment failed: {str(e)}")
        logger.error(traceback.format_exc())
        print(f"Experiment {exp_name} failed.")
        raise


def main():
    """Run one experiment from a released YAML configuration."""
    parser = argparse.ArgumentParser(
        description="EAN experiment runner",
        epilog="""
Examples:
  python main.py --config configs/paper/toxcast/seed42.yaml
        """
    )

    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to a YAML configuration file'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print configurations without executing experiments'
    )

    args = parser.parse_args()
    config_path = Path(args.config)

    if not config_path.exists():
        raise FileNotFoundError(f"Path does not exist: {config_path}")
    if not config_path.is_file():
        raise ValueError(f"Expected a YAML configuration file: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.dry_run:
        import json
        print(json.dumps(config, indent=2, default=str))
        return

    run_experiment(config)


if __name__ == '__main__':
    main()
