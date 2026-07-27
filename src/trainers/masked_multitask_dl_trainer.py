"""Masked multi-task trainer for PyTorch molecular predictors.

Companion to MaskedMultiTaskMLTrainer (sklearn) and NativeMultiTaskMLTrainer
(unimol_tools): handles models that train all K endpoints in one shot.

Contract
--------
- Model emits ``(B, K)`` logits/values; target arrives as ``(B, K)`` (with NaN
  for unmeasured endpoints, e.g. Tox21 / ToxCast / SIDER / ClinTox / MUV).
- Loss is a Masked* loss (``MaskedBCEWithLogits`` for cls, ``MaskedMSE`` for
  reg) — selected automatically when ``loss.type`` not in config.
- Per-endpoint ROC-AUC / PR-AUC / accuracy (cls) or RMSE / MAE / R² (reg) is
  computed at eval, then unweighted-meaned over the K-ish endpoints that had
  ≥1 finite label in the eval split. The mean (and ``n_tasks_evaluated``) is
  the headline number reported to ``standard.{split}_mean_<metric>``.

YAML usage
----------
.. code-block:: yaml

    trainer:
      type: MaskedMultiTaskDLTrainer
      params:
        batch_size: 64
        epochs: 100
        lr: 0.0005
        early_stopping_patience: 30
        task_type: classification        # or regression
"""

from __future__ import annotations

import logging
from math import sqrt
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as _TorchDataLoader

from torch_geometric.loader import DataLoader as PygDataLoader

from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.core.registry import LOSSES, TRAINERS
from src.trainers.base import BaseTrainer

logger = logging.getLogger(__name__)


@TRAINERS.register("MaskedMultiTaskDLTrainer")
class MaskedMultiTaskDLTrainer(BaseTrainer):
    """Multi-task DL trainer with NaN-mask loss + per-task metric aggregation."""

    def __init__(self, model, config, artifact_manager=None, evaluator=None,
                 task_type: str = "classification",
                 skip_metric_on_constant: bool = True):
        super().__init__(model, config, evaluator, artifact_manager=artifact_manager)
        self.task_type = task_type.lower()
        if self.task_type not in ("classification", "regression"):
            raise ValueError(f"task_type must be classification|regression, got {task_type!r}")
        self.skip_metric_on_constant = skip_metric_on_constant

        # device
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self._get_pytorch_model().to(self.device)
        if self.artifact:
            self.artifact.logger.info(f"Model moved to {self.device}")
            self.artifact.logger.info(f"Task type: {self.task_type}")

        # loss: default to MaskedBCE for cls, MaskedMSE for reg
        loss_cfg = dict(config.get('loss', {}) or {})
        if 'type' not in loss_cfg:
            loss_cfg['type'] = 'MaskedBCEWithLogits' if self.task_type == 'classification' else 'MaskedMSE'
        self.criterion = LOSSES.build(loss_cfg).to(self.device)
        if self.artifact:
            self.artifact.logger.info(f"Loss function: {loss_cfg['type']}")

        # optim
        lr = config.get('params', {}).get('lr', 0.001)
        self.optimizer = torch.optim.Adam(self._get_pytorch_model().parameters(), lr=lr)

        # train loop hyperparams
        params = config.get('params', {}) or {}
        self.epochs = params.get('epochs', 100)
        self.batch_size = params.get('batch_size', 32)
        self.early_stopping_patience = params.get('early_stopping_patience', 30)
        self.seed = int(params.get('seed', config.get('seed', 42)))

    # ------------------------------------------------------------------ #
    # PyG glue (model.model is the inner nn.Module; .__call__ takes a batch)
    # ------------------------------------------------------------------ #

    def _get_pytorch_model(self):
        return getattr(self.model, 'model', self.model)

    def _is_pyg_records(self, records):
        from torch_geometric.data import Data as PygData
        if not records:
            return False
        return isinstance(records[0].features, PygData)

    def _build_loader(self, records, shuffle=False):
        clean = [r for r in records if r.features is not None]
        gen = torch.Generator().manual_seed(self.seed) if shuffle else None
        if self._is_pyg_records(clean):
            data_list = [r.features for r in clean]
            return PygDataLoader(data_list, batch_size=self.batch_size,
                                 shuffle=shuffle, generator=gen)
        # numpy-array featurizer (ChemBERTa): pack (features, target) as
        # tensors and use the plain torch DataLoader.
        features = np.stack([np.asarray(r.features) for r in clean]).astype(np.float32)
        targets = np.stack([
            np.asarray(r.target, dtype=np.float32) if isinstance(r.target, np.ndarray)
            else np.array([r.target], dtype=np.float32)
            for r in clean
        ])
        tensor_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(features), torch.from_numpy(targets)
        )
        return _TorchDataLoader(tensor_dataset, batch_size=self.batch_size,
                                shuffle=shuffle, generator=gen)

    def _forward_and_target(self, batch):
        """Return (pred, target) for a batch — covers both PyG and tensor paths."""
        if hasattr(batch, 'y'):
            pred = self.model(batch)
            target = batch.y.float()
        else:
            # tensor batch: (features, target)
            features, target = batch
            features = features.to(self.device)
            target = target.to(self.device).float()
            pred = self.model(features)
        if pred.shape != target.shape:
            target = target.view(pred.shape)
        return pred, target

    # ------------------------------------------------------------------ #
    # train / eval loops
    # ------------------------------------------------------------------ #

    def _batch_size_of(self, batch):
        return int(batch.num_graphs) if hasattr(batch, 'num_graphs') else int(batch[0].shape[0])

    def _move_batch(self, batch):
        return batch.to(self.device) if hasattr(batch, 'to') and hasattr(batch, 'y') else batch

    def _train_epoch(self, loader):
        self._get_pytorch_model().train()
        total = 0.0
        n_seen = 0
        for batch in loader:
            batch = self._move_batch(batch)
            self.optimizer.zero_grad()
            pred, target = self._forward_and_target(batch)
            loss = self.criterion(pred, target)
            loss.backward()
            self.optimizer.step()
            bs = self._batch_size_of(batch)
            total += float(loss.item()) * bs
            n_seen += bs
        return total / max(n_seen, 1)

    def _eval_loss(self, loader):
        self._get_pytorch_model().eval()
        total = 0.0
        n_seen = 0
        with torch.no_grad():
            for batch in loader:
                batch = self._move_batch(batch)
                pred, target = self._forward_and_target(batch)
                loss = self.criterion(pred, target)
                bs = self._batch_size_of(batch)
                total += float(loss.item()) * bs
                n_seen += bs
        return total / max(n_seen, 1)

    def _collect_predictions(self, loader):
        """Return ``(scores, targets)`` both shape ``(N, K)``."""
        self._get_pytorch_model().eval()
        scores_all = []
        targets_all = []
        with torch.no_grad():
            for batch in loader:
                batch = self._move_batch(batch)
                logits, target = self._forward_and_target(batch)
                if self.task_type == 'classification':
                    score = torch.sigmoid(logits)
                else:
                    score = logits
                scores_all.append(score.cpu().numpy())
                targets_all.append(target.cpu().numpy())
        if not scores_all:
            return np.zeros((0, 1)), np.zeros((0, 1))
        return np.concatenate(scores_all, axis=0), np.concatenate(targets_all, axis=0)

    # ------------------------------------------------------------------ #
    # metric aggregation (mirrors MaskedMultiTaskMLTrainer)
    # ------------------------------------------------------------------ #

    def _per_task_metrics(self, Y: np.ndarray, scores: np.ndarray) -> Dict:
        K = Y.shape[1] if Y.ndim == 2 else 1
        per_task: Dict[str, Dict[str, float]] = {}
        rocs, prcs, accs, rmses, maes, r2s = [], [], [], [], [], []

        for k in range(K):
            y_k = Y[:, k] if Y.ndim == 2 else Y
            mask = ~np.isnan(y_k)
            if mask.sum() == 0:
                continue
            y_eval = y_k[mask]
            s_eval = (scores[mask, k] if scores.ndim == 2 else scores[mask])

            task_metrics: Dict[str, float] = {"n_eval": int(mask.sum())}

            if self.task_type == "classification":
                if len(np.unique(y_eval)) < 2:
                    if not self.skip_metric_on_constant:
                        logger.warning("Task %d: 1 class only in eval; metric NaN", k)
                    task_metrics.update({"roc_auc": float("nan"), "pr_auc": float("nan")})
                else:
                    roc = float(roc_auc_score(y_eval, s_eval))
                    prc = float(average_precision_score(y_eval, s_eval))
                    task_metrics.update({"roc_auc": roc, "pr_auc": prc})
                    rocs.append(roc); prcs.append(prc)
                hard = (s_eval >= 0.5).astype(int)
                acc = float((hard == y_eval.astype(int)).mean())
                task_metrics["accuracy"] = acc
                accs.append(acc)
            else:
                rmse = float(sqrt(mean_squared_error(y_eval, s_eval)))
                mae = float(mean_absolute_error(y_eval, s_eval))
                try:
                    r2 = float(r2_score(y_eval, s_eval))
                except Exception:
                    r2 = float("nan")
                task_metrics.update({"rmse": rmse, "mae": mae, "r2": r2})
                rmses.append(rmse); maes.append(mae); r2s.append(r2)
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

    def run(self, train_records, valid_records=None, test_records=None) -> Dict[str, float]:
        if self.artifact:
            self.artifact.logger.info(">>> [MaskedMultiTaskDL] training start")

        train_loader = self._build_loader(train_records, shuffle=True)
        valid_loader = self._build_loader(valid_records) if valid_records else None

        best_loss = float('inf')
        best_state = None
        patience = 0

        for epoch in range(self.epochs):
            train_loss = self._train_epoch(train_loader)
            valid_loss = self._eval_loss(valid_loader) if valid_loader else None

            msg = f"Epoch {epoch+1}/{self.epochs} | Train Loss: {train_loss:.4f}"
            if valid_loss is not None:
                msg += f" | Valid Loss: {valid_loss:.4f}"
            if self.artifact:
                self.artifact.logger.info(msg)

            monitor = valid_loss if valid_loss is not None else train_loss
            if monitor < best_loss - 1e-6:
                best_loss = monitor
                best_state = {k: v.detach().cpu().clone() for k, v in self._get_pytorch_model().state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= self.early_stopping_patience:
                    if self.artifact:
                        self.artifact.logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state is not None:
            self._get_pytorch_model().load_state_dict(best_state)

        # evaluate per-task
        unified = {"standard": {}, "per_task": {}}
        flat: Dict[str, float] = {}
        for subset_name, subset in (("valid", valid_records), ("test", test_records)):
            if not subset:
                continue
            loader = self._build_loader(subset)
            scores, targets = self._collect_predictions(loader)
            agg = self._per_task_metrics(targets, scores)
            for name, val in agg["mean"].items():
                key = f"{subset_name}_{name}"
                flat[key] = val
                unified["standard"][key] = val
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    try:
                        print(f"    {subset_name.title()} {name}: {float(val):.4f}")
                    except Exception:
                        pass
            unified["per_task"][subset_name] = agg["per_task"]

        if self.artifact:
            n_train = len(train_records) if train_records else 0
            n_valid = len(valid_records) if valid_records else 0
            n_test = len(test_records) if test_records else 0
            unified["experiment_name"] = self.config.get('experiment_name', 'unknown')
            unified["timestamp"] = self.artifact.timestamp
            unified["dataset_info"] = {
                "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
            }
            self.artifact.save_metrics(unified, filename="metrics.json")

        return flat
