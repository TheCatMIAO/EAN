"""Scikit-learn random forest wrappers used by the PDV-RF expert."""

import numpy as np
import joblib
import os
from typing import List


from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.models.base import BaseModel, MODELS
from src.data.structures import DataRecord


class SklearnBase(BaseModel):
    _target_dtype = np.float32

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = None

    def _collate_features(self, dataset: List[DataRecord]) -> np.ndarray:
        if not dataset:
            raise ValueError("Dataset is empty.")

        # Validate all records have features
        features = []
        for i, record in enumerate(dataset):
            if record.features is None:
                raise ValueError(
                    f"Record {i} (mol_id: {record.mol_id}) has no features. "
                    f"Ensure featurization completed successfully."
                )
            features.append(record.features)

        try:
            arr = np.array(features, dtype=np.float32)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Failed to convert features to numpy array. "
                f"This may indicate inconsistent feature dimensions or types. "
                f"Error: {e}"
            )

        # Random forests reject NaN and infinite values. Sanitize descriptor
        # failures using the same zero fallback as the PDV featurizer.
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def _collate_targets(self, dataset: List[DataRecord]) -> np.ndarray:
        targets = [d.target for d in dataset]
        return np.array(targets, dtype=self._target_dtype)

    def fit(self, train_data: List[DataRecord], valid_data: List[DataRecord] = None):
        X_train = self._collate_features(train_data)
        y_train = self._collate_targets(train_data)
        self.model.fit(X_train, y_train)

    def predict(self, dataset: List[DataRecord]) -> np.ndarray:
        X = self._collate_features(dataset)
        return self.model.predict(X)

    def save(self, path: str):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)


@MODELS.register("RandomForestRegressor")
class RFRegressorWrapper(SklearnBase):
    def __init__(self, n_estimators=100, max_depth=None, n_jobs=-1,
                 min_samples_split=2, min_samples_leaf=1, max_features=None,
                 random_state=None, **kwargs):
        super().__init__(**kwargs)
        rf_kwargs = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state if random_state is not None else kwargs.get('seed', 42),
        )
        if max_features is not None:
            rf_kwargs['max_features'] = max_features
        self.model = RandomForestRegressor(**rf_kwargs)


@MODELS.register("RandomForestClassifier")
class RFClassifierWrapper(SklearnBase):
    _target_dtype = np.int64

    def __init__(self, n_estimators=100, max_depth=None, n_jobs=-1,
                 min_samples_split=2, min_samples_leaf=1, max_features=None,
                 random_state=None, **kwargs):
        super().__init__(**kwargs)
        rf_kwargs = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state if random_state is not None else kwargs.get('seed', 42),
        )
        if max_features is not None:
            rf_kwargs['max_features'] = max_features
        self.model = RandomForestClassifier(**rf_kwargs)

    def predict_proba(self, dataset: List[DataRecord]) -> np.ndarray:
        X = self._collate_features(dataset)
        return self.model.predict_proba(X)
