"""Unified utilities for saving molecule-level model predictions."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


MOLECULE_PREDICTION_COLUMNS = [
    'mol_id',
    'smiles',
    'true_value',
    'predicted_value',
    'predicted_score',
    'subset',
    'experiment_name',
    'dataset_name',
]


def _infer_dataset_name(dataset_params: Dict[str, Any]) -> Optional[str]:
    dataset_name = dataset_params.get('name')
    if dataset_name:
        return str(dataset_name)

    dataset_path = dataset_params.get('path')
    if dataset_path:
        stem = Path(str(dataset_path)).stem
        if stem.endswith('_mol'):
            stem = stem[:-4]
        return stem or None

    return None


def extract_prediction_metadata(
    config: Optional[Dict[str, Any]],
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract the metadata fields retained in final prediction tables."""
    config = config or {}
    full_config = config.get('full_config', config) or {}
    dataset_config = full_config.get('dataset', {}) or {}
    dataset_params = dataset_config.get('params', {}) or {}

    return {
        'experiment_name': full_config.get('experiment_name', config.get('experiment_name')),
        'dataset_name': _infer_dataset_name(dataset_params),
    }


def standardize_molecule_predictions(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    overwrite_metadata: bool = False,
) -> pd.DataFrame:
    """Ensure molecule prediction exports always follow the final compact schema."""
    df = df.copy()
    metadata = extract_prediction_metadata(config)

    for key, value in metadata.items():
        if key not in df.columns:
            df[key] = value
        elif overwrite_metadata:
            df[key] = value
        else:
            df[key] = df[key].where(df[key].notna(), value)

    if 'predicted_score' in df.columns:
        # Multi-task rows store per-task probabilities as a list; single-task as
        # a scalar float. `pd.to_numeric` silently coerces lists to NaN, so only
        # apply it when the column is scalar-typed.
        sample = next((v for v in df['predicted_score'] if v is not None and not (isinstance(v, float) and pd.isna(v))), None)
        if not isinstance(sample, (list, tuple)):
            df['predicted_score'] = pd.to_numeric(df['predicted_score'], errors='coerce')

    for column in MOLECULE_PREDICTION_COLUMNS:
        if column not in df.columns:
            df[column] = None

    return df[MOLECULE_PREDICTION_COLUMNS].copy()


class PredictionSaver:
    """Unified utility for saving model predictions to disk."""

    @staticmethod
    def save_molecule_predictions(
        records: List,
        predictions: Union[List, dict],
        subset: str,
        output_path: Union[str, Path]
    ) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = []
        for record in records:
            mol_id = record.mol_id if hasattr(record, 'mol_id') else record.id

            if isinstance(predictions, dict):
                pred = predictions.get(mol_id, None)
            else:
                idx = records.index(record)
                pred = predictions[idx] if idx < len(predictions) else None

            if pred is None:
                logger.warning(f"No prediction found for molecule {mol_id}")
                continue

            true_value = getattr(record, 'target', None)
            data.append({
                'mol_id': mol_id,
                'smiles': record.smiles if hasattr(record, 'smiles') else getattr(record, 'smiles', ''),
                'true_value': true_value,
                'predicted_value': pred,
                'subset': subset,
            })

        df = pd.DataFrame(data)
        if output_path.exists():
            existing_df = pd.read_csv(output_path)
            df = pd.concat([existing_df, df], ignore_index=True)

        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(data)} {subset} predictions to {output_path}")

    @staticmethod
    def load_molecule_predictions(predictions_path: Union[str, Path]) -> pd.DataFrame:
        predictions_path = Path(predictions_path)
        if not predictions_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

        df = pd.read_csv(predictions_path)
        logger.info(f"Loaded {len(df)} predictions from {predictions_path}")
        return df
