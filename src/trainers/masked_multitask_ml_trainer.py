"""Masked multi-task ML trainer for sklearn-style models on MoleculeNet-style
multi-label datasets (Tox21, ToxCast, SIDER, ClinTox, MUV).

Why this trainer exists
-----------------------
MoleculeNet's multi-label classification datasets carry NaN labels per
endpoint (a molecule may have been tested on assay A but not assay B).
Vanilla sklearn estimators reject NaN labels, so the standard MLTrainer
crashes the moment we hand it a 12-column Tox21 target.

This trainer trains **one sklearn estimator per endpoint**, masking out
the rows whose label is NaN for that endpoint, then aggregates per-task
metrics and reports their unweighted mean — the metric used by Uni-Mol,
MoleBLEND, GraphMVP, etc.

Config contract
---------------
- ``trainer.type: MaskedMultiTaskMLTrainer``
- ``trainer.params.task_type``: ``classification`` (regression also supported)
- ``trainer.params.skip_metric_on_constant``: bool (default True) — skip a
  task whose split has only one class (ROC-AUC undefined).
- ``model``: a random forest wrapper used as the *single* estimator template;
  the trainer ``sklearn.base.clone``s it per endpoint.
- ``dataset``: a multi-task dataset where each ``DataRecord.target`` is a
  1-D array of length K (the number of endpoints). ``OGBMolBenchmark``
  with multiple ``target_cols`` produces this shape automatically.

Metrics
-------
Per-task ROC-AUC / PR-AUC (classification), per-task RMSE / MAE / R²
(regression), plus the unweighted mean over tasks that had ≥ 1 finite
label in the eval split. Written to ``metrics.json`` under
``standard.{split}_mean_<metric>`` and ``per_task.{split}.task_<i>.<metric>``.
"""

from __future__ import annotations

import logging
from math import sqrt
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.core.registry import TRAINERS
from src.data.structures import DataRecord
from src.trainers.base import BaseTrainer

logger = logging.getLogger(__name__)


@TRAINERS.register("MaskedMultiTaskMLTrainer")
class MaskedMultiTaskMLTrainer(BaseTrainer):
    """Per-endpoint sklearn training with NaN-label masking."""

    def __init__(self, model, config, evaluator=None, task=None, artifact_manager=None,
                 task_type: str = "classification",
                 skip_metric_on_constant: bool = True):
        super().__init__(model, config, evaluator, task, artifact_manager)
        self.task_type = task_type.lower()
        if self.task_type not in ("classification", "regression"):
            raise ValueError(f"task_type must be classification|regression, got {task_type!r}")
        self.skip_metric_on_constant = skip_metric_on_constant
        self.per_task_models: List = []

    # ------------------------------------------------------------------ #
    # data plumbing
    # ------------------------------------------------------------------ #

    @staticmethod
    def _stack_features(data: List[DataRecord]) -> np.ndarray:
        return np.array([d.features for d in data], dtype=np.float32)

    @staticmethod
    def _stack_targets(data: List[DataRecord]) -> np.ndarray:
        """Stack record targets into (N, K). Accepts list/np.ndarray/scalar."""
        arr = np.array([np.atleast_1d(np.asarray(d.target, dtype=float)) for d in data])
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr  # shape (N, K)

    # ------------------------------------------------------------------ #
    # core fit / predict
    # ------------------------------------------------------------------ #

    def _template_estimator(self):
        """Pull the inner sklearn estimator out of the project's wrapper."""
        inner = getattr(self.model, "model", None)
        if inner is None:
            raise ValueError(
                "MaskedMultiTaskMLTrainer expects a sklearn-wrapper model "
                "(e.g. RandomForestClassifier) with .model attribute."
            )
        return inner

    def fit_per_task(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Train one cloned estimator per endpoint, masking NaN labels."""
        template = self._template_estimator()
        K = Y.shape[1]
        self.per_task_models = []
        for k in range(K):
            y_k = Y[:, k]
            mask = ~np.isnan(y_k)
            if mask.sum() < 2:
                logger.warning("Task %d: only %d valid labels — skipped",
                               k, int(mask.sum()))
                self.per_task_models.append(None)
                continue

            est = clone(template)
            y_fit = y_k[mask]
            if self.task_type == "classification":
                y_fit = y_fit.astype(np.int64)
            est.fit(X[mask], y_fit)
            self.per_task_models.append(est)

    def predict_matrix(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (preds, scores), both shape (N, K).

        For classification, ``scores`` is the positive-class probability when
        available, else falls back to predictions.
        For regression, ``preds == scores``.
        """
        N = X.shape[0]
        K = len(self.per_task_models)
        preds = np.full((N, K), np.nan, dtype=float)
        scores = np.full((N, K), np.nan, dtype=float)
        for k, est in enumerate(self.per_task_models):
            if est is None:
                continue
            preds[:, k] = est.predict(X)
            if self.task_type == "classification" and hasattr(est, "predict_proba"):
                proba = est.predict_proba(X)
                # binary classifier with both classes seen → use positive-class col
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    scores[:, k] = proba[:, 1]
                else:
                    scores[:, k] = proba.ravel()
            else:
                scores[:, k] = preds[:, k]
        return preds, scores

    # ------------------------------------------------------------------ #
    # metric aggregation
    # ------------------------------------------------------------------ #

    def _per_task_metrics(self, Y_true: np.ndarray, preds: np.ndarray, scores: np.ndarray) -> Dict:
        """Compute per-task metrics, aggregating mean over non-skipped tasks."""
        K = Y_true.shape[1]
        per_task: Dict[str, Dict[str, float]] = {}
        rocs, prcs, accs, rmses, maes, r2s = [], [], [], [], [], []

        for k in range(K):
            y_k = Y_true[:, k]
            mask = ~np.isnan(y_k)
            if mask.sum() == 0:
                continue
            y_eval = y_k[mask]
            p_eval = preds[mask, k]
            s_eval = scores[mask, k]

            task_metrics: Dict[str, float] = {"n_eval": int(mask.sum())}

            if self.task_type == "classification":
                # ROC-AUC undefined if only one class in eval split
                if len(np.unique(y_eval)) < 2:
                    if not self.skip_metric_on_constant:
                        logger.warning("Task %d eval split has 1 class — metric set to NaN", k)
                    task_metrics.update({"roc_auc": np.nan, "pr_auc": np.nan})
                else:
                    roc = float(roc_auc_score(y_eval, s_eval))
                    prc = float(average_precision_score(y_eval, s_eval))
                    task_metrics.update({"roc_auc": roc, "pr_auc": prc})
                    rocs.append(roc)
                    prcs.append(prc)
                acc = float((p_eval == y_eval).mean())
                task_metrics["accuracy"] = acc
                accs.append(acc)
            else:
                rmse = float(sqrt(mean_squared_error(y_eval, p_eval)))
                mae = float(mean_absolute_error(y_eval, p_eval))
                try:
                    r2 = float(r2_score(y_eval, p_eval))
                except Exception:
                    r2 = float("nan")
                task_metrics.update({"rmse": rmse, "mae": mae, "r2": r2})
                rmses.append(rmse)
                maes.append(mae)
                r2s.append(r2)

            per_task[f"task_{k}"] = task_metrics

        mean_metrics: Dict[str, float] = {}
        if self.task_type == "classification":
            if rocs:
                mean_metrics["mean_roc_auc"] = float(np.mean(rocs))
            if prcs:
                mean_metrics["mean_pr_auc"] = float(np.mean(prcs))
            if accs:
                mean_metrics["mean_accuracy"] = float(np.mean(accs))
            mean_metrics["n_tasks_evaluated"] = len(rocs)
        else:
            if rmses:
                mean_metrics["mean_rmse"] = float(np.mean(rmses))
                mean_metrics["mean_mae"] = float(np.mean(maes))
                mean_metrics["mean_r2"] = float(np.mean(r2s))
            mean_metrics["n_tasks_evaluated"] = len(rmses)

        return {"mean": mean_metrics, "per_task": per_task}

    # ------------------------------------------------------------------ #
    # main loop
    # ------------------------------------------------------------------ #

    def run(self, train_data, valid_data=None, test_data=None) -> Dict[str, float]:
        print(">>> [MaskedMultiTask] Start Fitting...")
        X_train = self._stack_features(train_data)
        Y_train = self._stack_targets(train_data)
        K = Y_train.shape[1]
        if K < 2:
            logger.warning(
                "MaskedMultiTaskMLTrainer was given K=%d task; consider using MLTrainer.",
                K,
            )

        # per-task NaN diagnostics
        per_task_finite = [int((~np.isnan(Y_train[:, k])).sum()) for k in range(K)]
        print(f"    Tasks: K={K}; per-task valid labels (train): "
              f"min={min(per_task_finite)} median={int(np.median(per_task_finite))} "
              f"max={max(per_task_finite)}")

        self.fit_per_task(X_train, Y_train)
        print(">>> [MaskedMultiTask] Fit Complete "
              f"({sum(1 for m in self.per_task_models if m is not None)}/{K} tasks trained)")

        unified_metrics = {"standard": {}, "per_task": {}}
        flat_metrics: Dict[str, float] = {}

        for subset_name, subset in (("valid", valid_data), ("test", test_data)):
            if not subset:
                continue
            print(f">>> [MaskedMultiTask] Evaluating on {subset_name.title()} Set...")
            X = self._stack_features(subset)
            Y = self._stack_targets(subset)
            preds, scores = self.predict_matrix(X)
            agg = self._per_task_metrics(Y, preds, scores)
            for name, val in agg["mean"].items():
                key = f"{subset_name}_{name}"
                flat_metrics[key] = val
                unified_metrics["standard"][key] = val
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    try:
                        print(f"    {subset_name.title()} {name}: {float(val):.4f}")
                    except (ValueError, TypeError):
                        print(f"    {subset_name.title()} {name}: {val}")
            unified_metrics["per_task"][subset_name] = agg["per_task"]

        # persist predictions
        if self.artifact and (train_data or valid_data or test_data):
            import pandas as pd
            rows = []
            for subset_name, subset in (("train", train_data),
                                        ("valid", valid_data),
                                        ("test", test_data)):
                if not subset:
                    continue
                X = self._stack_features(subset)
                preds, scores = self.predict_matrix(X)
                Y = self._stack_targets(subset)
                for i, r in enumerate(subset):
                    row = {
                        "mol_id": r.mol_id,
                        "smiles": r.smiles,
                        "subset": subset_name,
                    }
                    for k in range(preds.shape[1]):
                        row[f"true_task_{k}"] = Y[i, k]
                        row[f"pred_task_{k}"] = preds[i, k]
                        row[f"score_task_{k}"] = scores[i, k]
                    rows.append(row)
            molecule_df = pd.DataFrame(rows)
            pred_path = self.artifact.pred_dir / "molecule_predictions.csv"
            molecule_df.to_csv(pred_path, index=False)
            print(f">>> [MaskedMultiTask] Saved predictions to {pred_path}")

        if self.artifact:
            n_train = len(train_data) if train_data else 0
            n_valid = len(valid_data) if valid_data else 0
            n_test = len(test_data) if test_data else 0
            unified_metrics["experiment_name"] = self.config.get("experiment_name", "unknown")
            unified_metrics["timestamp"] = self.artifact.timestamp
            unified_metrics["dataset_info"] = {
                "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
                "n_tasks": K,
            }
            self.artifact.save_metrics(unified_metrics, filename="metrics.json")
            print("\n>>> [MaskedMultiTask] Saved unified metrics to metrics.json")

        return flat_metrics
