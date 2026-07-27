"""Native multi-task ML trainer — for wrappers that handle K endpoints inside
a single fit call.

When to use this instead of ``MaskedMultiTaskMLTrainer``
--------------------------------------------------------
``MaskedMultiTaskMLTrainer`` is the right choice for sklearn-style models
(``RandomForest`` etc.): it clones K estimators, one per endpoint, masking
NaN labels per task. For sklearn that's cheap.

For wrappers backed by an expensive deep model (e.g. ``UniMolWrapper``
calling DeepModeling's MolTrain), the same per-endpoint loop means K full
GPU finetunes — 10+ minutes × 12 tasks on Tox21 = 2+ hours per yaml.
Native multi-task models already do all K tasks in one fit, so we want
to call fit ONCE and let the wrapper handle multi-output internally.

Contract on the model
---------------------
- ``model.fit(train_records)`` — train on all K endpoints jointly. Records'
  ``target`` is a length-K ``np.ndarray`` (NaN allowed for missing labels).
- ``model.predict_proba(records)`` — return a ``(N, K)`` array of positive-class
  probabilities (cls) or raw predictions (reg).
- ``model.predict(records)`` — optional; can be derived from ``predict_proba``.

Reporting
---------
Identical to ``MaskedMultiTaskMLTrainer``: per-task metrics + unweighted
mean across endpoints with ≥ 1 finite label in the eval split, written
to ``metrics.json`` under ``standard.{split}_mean_<metric>``.

YAML usage
----------
.. code-block:: yaml

    trainer:
      type: NativeMultiTaskMLTrainer
      params:
        task_type: classification        # or 'regression'
        skip_metric_on_constant: true
"""

from __future__ import annotations

import logging
from math import sqrt
from typing import Dict, List, Optional

import numpy as np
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


@TRAINERS.register("NativeMultiTaskMLTrainer")
class NativeMultiTaskMLTrainer(BaseTrainer):
    """One-shot multi-task fit, then per-task metric aggregation."""

    def __init__(self, model, config, evaluator=None, task=None, artifact_manager=None,
                 task_type: str = "classification",
                 skip_metric_on_constant: bool = True):
        super().__init__(model, config, evaluator, task, artifact_manager)
        self.task_type = task_type.lower()
        if self.task_type not in ("classification", "regression"):
            raise ValueError(f"task_type must be classification|regression, got {task_type!r}")
        self.skip_metric_on_constant = skip_metric_on_constant

    # ------------------------------------------------------------------ #
    @staticmethod
    def _stack_targets(data: List[DataRecord]) -> np.ndarray:
        """Stack record targets into ``(N, K)``."""
        arr = np.array([np.atleast_1d(np.asarray(d.target, dtype=float)) for d in data])
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    # ------------------------------------------------------------------ #
    def _per_task_metrics(self, Y_true: np.ndarray,
                          preds: np.ndarray, scores: np.ndarray) -> Dict:
        """Same aggregation as MaskedMultiTaskMLTrainer."""
        K = Y_true.shape[1]
        per_task: Dict[str, Dict[str, float]] = {}
        rocs, prcs, accs, rmses, maes, r2s = [], [], [], [], [], []

        for k in range(K):
            y_k = Y_true[:, k]
            mask = ~np.isnan(y_k)
            if mask.sum() == 0:
                continue
            y_eval = y_k[mask]
            p_eval = preds[mask, k] if preds.ndim == 2 else preds[mask]
            s_eval = scores[mask, k] if scores.ndim == 2 else scores[mask]

            task_metrics: Dict[str, float] = {"n_eval": int(mask.sum())}

            if self.task_type == "classification":
                if len(np.unique(y_eval)) < 2:
                    if not self.skip_metric_on_constant:
                        logger.warning("Task %d eval split has 1 class — metric NaN", k)
                    task_metrics.update({"roc_auc": float("nan"), "pr_auc": float("nan")})
                else:
                    roc = float(roc_auc_score(y_eval, s_eval))
                    prc = float(average_precision_score(y_eval, s_eval))
                    task_metrics.update({"roc_auc": roc, "pr_auc": prc})
                    rocs.append(roc)
                    prcs.append(prc)
                hard = (p_eval >= 0.5).astype(int) if p_eval.dtype.kind == "f" else p_eval
                acc = float((hard == y_eval.astype(int)).mean())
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
    def run(self, train_data, valid_data=None, test_data=None) -> Dict[str, float]:
        print(">>> [NativeMultiTask] Start Fitting (model handles K endpoints internally)...")
        Y_train = self._stack_targets(train_data)
        K = Y_train.shape[1]
        per_task_finite = [int((~np.isnan(Y_train[:, k])).sum()) for k in range(K)]
        print(f"    K={K}; per-task valid train labels: "
              f"min={min(per_task_finite)} median={int(np.median(per_task_finite))} "
              f"max={max(per_task_finite)}")

        # One-shot multi-task fit — model dispatches to native multitask code path.
        self.model.fit(train_data)
        print(">>> [NativeMultiTask] Fit Complete.")

        unified_metrics = {"standard": {}, "per_task": {}}
        flat_metrics: Dict[str, float] = {}

        for subset_name, subset in (("valid", valid_data), ("test", test_data)):
            if not subset:
                continue
            print(f">>> [NativeMultiTask] Evaluating on {subset_name.title()} Set...")
            Y = self._stack_targets(subset)
            # For native multi-task models we expect predict_proba to return (N, K)
            # probabilities (cls) or raw predictions (reg). predict() may not align
            # with K endpoints for all wrappers, so prefer predict_proba and re-derive
            # hard labels from probabilities when needed.
            scores = self.model.predict_proba(subset) if hasattr(self.model, "predict_proba") \
                     else self.model.predict(subset)
            scores = np.asarray(scores, dtype=float)
            if scores.ndim == 1:
                scores = scores.reshape(-1, 1)
            preds = (scores >= 0.5).astype(int) if self.task_type == "classification" else scores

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
            print("\n>>> [NativeMultiTask] Saved unified metrics to metrics.json")

        return flat_metrics
