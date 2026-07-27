"""``MaskedMultiTaskMLPTrainer`` — MLP/torch trainer with NaN-masked loss for
multi-label classification (Tox21, ToxCast, SIDER, etc.).

The vanilla ``MLPTrainer`` flattens targets to ``(B, 1)`` and ignores the
multi-endpoint structure of MoleculeNet's multi-label datasets. This trainer:

* Reshapes targets to ``(B, T)`` where T is the number of endpoints.
* Applies a Bernoulli mask per (sample, endpoint) cell — NaN labels are
  dropped from the loss and the gradient.
* Supports the EvidenceArbitration auxiliary outputs (per-expert pred,
  alpha cache) so downstream inspection scripts keep working.

Use this trainer when ``dataset.params.task_type=classification`` and
the dataset has multiple target columns (NaN-allowed).
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.core.registry import TRAINERS
from src.trainers.base import BaseTrainer
from src.training.prediction_saver import standardize_molecule_predictions

logger = logging.getLogger(__name__)


@TRAINERS.register("MaskedMultiTaskMLPTrainer")
class MaskedMultiTaskMLPTrainer(BaseTrainer):
    """Multi-endpoint torch trainer with NaN-masked BCEWithLogits loss.

    Notes
    -----
    * Only supports classification for now (the typical multi-task MoleculeNet
      case). Multi-target regression hook is straightforward to add later.
    * Assumes the model's ``forward(features)`` returns a tensor of shape
      ``(B, T)`` — matches EvidenceArbitration's contract when ``n_tasks=T``.
    """

    def __init__(self, model, config, artifact_manager, evaluator=None):
        super().__init__(model, config, evaluator, artifact_manager=artifact_manager)

        params = config.get("params", {}) or {}
        self.task_type = config.get("task_type", "classification")
        self.device = torch.device(
            config.get("device",
                       params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        )
        self.model.to(self.device)
        self.artifact.logger.info(f"Model moved to {self.device}")

        self.lr = float(params.get("lr", 1e-3))
        self.epochs = int(params.get("epochs", 100))
        self.batch_size = int(params.get("batch_size", 32))
        self.early_stopping_patience = int(params.get("early_stopping_patience", 10))
        self.seed = int(params.get("seed", config.get("seed", 42)))

        opt_name = str(params.get("optimizer", "Adam")).lower()
        weight_decay = float(params.get("weight_decay", 0.0))
        if opt_name == "adamw":
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self._scheduler_name = str(params.get("lr_scheduler", "none")).lower()
        self._scheduler = None
        self.pos_weight = float(params.get("pos_weight", 1.0))
        self.label_smoothing = float(params.get("label_smoothing", 0.0))

        self.artifact.logger.info(
            "MaskedMultiTaskMLPTrainer: lr=%.4g epochs=%d bs=%d patience=%d opt=%s wd=%g sched=%s pw=%g ls=%g",
            self.lr, self.epochs, self.batch_size, self.early_stopping_patience,
            opt_name, weight_decay, self._scheduler_name, self.pos_weight, self.label_smoothing,
        )

    # ------------------------------------------------------------------ #
    # Data plumbing
    # ------------------------------------------------------------------ #
    def _build_dataloader(self, records, shuffle=False):
        valid = [r for r in records if r.features is not None]
        if not valid:
            raise ValueError("No valid records (all features are None).")
        X = np.stack([r.features for r in valid])  # (N, F)
        # Target: shape (N, T) — pad scalars to length-1 tensor for uniformity.
        ys = []
        for r in valid:
            t = r.target
            arr = np.atleast_1d(np.asarray(t, dtype=float))
            ys.append(arr)
        Y = np.stack(ys, axis=0)  # (N, T) — NaN allowed
        mask = np.isfinite(Y).astype(np.float32)
        Y_clean = np.nan_to_num(Y, nan=0.0)  # safe to feed forward; mask later
        gen = torch.Generator().manual_seed(self.seed) if shuffle else None
        ds = TensorDataset(
            torch.from_numpy(X).float(),
            torch.from_numpy(Y_clean).float(),
            torch.from_numpy(mask).float(),
        )
        loader = DataLoader(ds, batch_size=self.batch_size,
                            shuffle=shuffle, generator=gen)
        return loader, valid

    # ------------------------------------------------------------------ #
    # Masked loss helpers
    # ------------------------------------------------------------------ #
    def _masked_bce_with_logits(self, logits, targets, mask, eps=1e-6):
        """``mask`` is 1.0 where the label is valid, 0 elsewhere. Applies pos_weight + label smoothing."""
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        if self.pos_weight != 1.0:
            pw = torch.full_like(logits, self.pos_weight)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none", pos_weight=pw,
            )
        else:
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none",
            )
        denom = mask.sum().clamp(min=eps)
        return (bce * mask).sum() / denom

    def _train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        n_seen = 0
        for X, y, m in loader:
            X = X.to(self.device); y = y.to(self.device); m = m.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(X)
            # EvidenceArbitration classifier path returns *fused logit* directly
            # (BCEWithLogits-compatible). For regression, replace with masked MSE.
            loss = self._masked_bce_with_logits(logits, y, m)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * X.size(0)
            n_seen += X.size(0)
        return total_loss / max(1, n_seen)

    def _valid_epoch(self, loader):
        self.model.eval()
        total_loss = 0.0
        n_seen = 0
        with torch.no_grad():
            for X, y, m in loader:
                X = X.to(self.device); y = y.to(self.device); m = m.to(self.device)
                logits = self.model(X)
                loss = self._masked_bce_with_logits(logits, y, m)
                total_loss += loss.item() * X.size(0)
                n_seen += X.size(0)
        return total_loss / max(1, n_seen)

    # ------------------------------------------------------------------ #
    # Run loop
    # ------------------------------------------------------------------ #
    def run(self, train_records, valid_records=None, test_records=None):
        train_loader, _ = self._build_dataloader(train_records, shuffle=True)
        valid_loader = None
        if valid_records:
            valid_loader, _ = self._build_dataloader(valid_records, shuffle=False)

        if self._scheduler_name == "cosine":
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=0.0)
        elif self._scheduler_name == "step":
            step_size = max(1, self.epochs // 3)
            self._scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=0.5)

        best_val = float("inf")
        best_epoch = 0
        for ep in range(self.epochs):
            tr_loss = self._train_epoch(train_loader)
            if self._scheduler is not None:
                self._scheduler.step()
            if valid_loader is not None:
                v_loss = self._valid_epoch(valid_loader)
                self.artifact.logger.info(
                    f"Epoch {ep+1}/{self.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {v_loss:.4f}"
                )
                if v_loss < best_val:
                    best_val = v_loss
                    best_epoch = ep
                    self.artifact.save_model(self.model.state_dict(), "best_model.pt")
                if ep - best_epoch >= self.early_stopping_patience:
                    self.artifact.logger.info(f"Early stop at ep {ep+1}")
                    break
            else:
                self.artifact.logger.info(
                    f"Epoch {ep+1}/{self.epochs} | Train Loss: {tr_loss:.4f}"
                )

        # Load best.
        if valid_loader is not None:
            ckpt = self.artifact.ckpt_dir / "best_model.pt"
            if ckpt.exists():
                self.model.load_state_dict(
                    torch.load(ckpt, map_location=self.device, weights_only=False)
                )

        return self._evaluate(train_records, valid_records, test_records)

    # ------------------------------------------------------------------ #
    # Predict + evaluate
    # ------------------------------------------------------------------ #
    def _predict_logits(self, records):
        loader, valid = self._build_dataloader(records, shuffle=False)
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for X, _y, _m in loader:
                X = X.to(self.device)
                logits = self.model(X)
                chunks.append(logits.cpu().numpy())
        return np.concatenate(chunks, axis=0), valid

    def _evaluate(self, train_records, valid_records, test_records):
        unified_metrics = {"standard": {}, "per_task": {}}
        flat_metrics = {}

        if valid_records:
            logits, recs = self._predict_logits(valid_records)
            probs = 1.0 / (1.0 + np.exp(-logits))
            targets = np.stack([
                np.atleast_1d(np.asarray(r.target, dtype=float)) for r in recs
            ], axis=0)
            m = self._compute_multi_task_metrics(targets, probs, "valid", unified_metrics)
            flat_metrics.update(m)

        if test_records:
            logits, recs = self._predict_logits(test_records)
            probs = 1.0 / (1.0 + np.exp(-logits))
            targets = np.stack([
                np.atleast_1d(np.asarray(r.target, dtype=float)) for r in recs
            ], axis=0)
            m = self._compute_multi_task_metrics(targets, probs, "test", unified_metrics)
            flat_metrics.update(m)

        if self.artifact:
            n_train = len(train_records) if train_records else 0
            n_valid = len(valid_records) if valid_records else 0
            n_test = len(test_records) if test_records else 0
            unified_metrics["experiment_name"] = self.config.get("experiment_name", "unknown")
            unified_metrics["timestamp"] = self.artifact.timestamp
            unified_metrics["dataset_info"] = {
                "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
            }
            self.artifact.save_metrics(unified_metrics, filename="metrics.json")
            self.artifact.save_model(self.model.state_dict(), name="model.pt")

        self._save_predictions_csv(train_records, valid_records, test_records)
        return flat_metrics

    def _compute_multi_task_metrics(self, y_true: np.ndarray, y_score: np.ndarray,
                                    split: str, unified: dict) -> dict:
        """Per-task ROC-AUC / accuracy / PR-AUC + unweighted mean across tasks
        that had at least 1 positive and 1 negative in the eval split."""
        from sklearn.metrics import (
            roc_auc_score, precision_recall_curve, auc, accuracy_score,
            matthews_corrcoef,
        )
        n_tasks = y_true.shape[1]
        per_task_roc, per_task_pr, per_task_acc, per_task_mcc = [], [], [], []
        per_task_dict = {}
        for t in range(n_tasks):
            yt = y_true[:, t]; ys = y_score[:, t]
            valid = np.isfinite(yt)
            if valid.sum() < 2 or len(np.unique(yt[valid])) < 2:
                continue
            yt_v = yt[valid]; ys_v = ys[valid]
            yp_v = (ys_v >= 0.5).astype(int)
            try:
                roc = float(roc_auc_score(yt_v, ys_v))
                per_task_roc.append(roc)
            except Exception:
                roc = float("nan")
            try:
                p, r, _ = precision_recall_curve(yt_v, ys_v)
                pr = float(auc(r, p))
                per_task_pr.append(pr)
            except Exception:
                pr = float("nan")
            try:
                acc = float(accuracy_score(yt_v, yp_v))
                per_task_acc.append(acc)
            except Exception:
                acc = float("nan")
            try:
                mcc = float(matthews_corrcoef(yt_v, yp_v))
                per_task_mcc.append(mcc)
            except Exception:
                mcc = float("nan")
            per_task_dict[f"task_{t}"] = {
                "roc_auc": roc, "pr_auc": pr, "accuracy": acc, "mcc": mcc,
                "n_pos": int((yt_v == 1).sum()), "n_neg": int((yt_v == 0).sum()),
            }
        mean_roc = float(np.mean(per_task_roc)) if per_task_roc else float("nan")
        mean_pr = float(np.mean(per_task_pr)) if per_task_pr else float("nan")
        mean_acc = float(np.mean(per_task_acc)) if per_task_acc else float("nan")
        mean_mcc = float(np.mean(per_task_mcc)) if per_task_mcc else float("nan")
        flat = {
            f"{split}_mean_roc_auc": mean_roc,
            f"{split}_mean_pr_auc": mean_pr,
            f"{split}_mean_accuracy": mean_acc,
            f"{split}_mean_mcc": mean_mcc,
            f"{split}_n_tasks_scored": len(per_task_roc),
        }
        for k, v in flat.items():
            try:
                self.artifact.logger.info(f"    {k}: {v:.4f}")
            except (TypeError, ValueError):
                self.artifact.logger.info(f"    {k}: {v}")
        unified["standard"].update(flat)
        unified["per_task"].setdefault(split, {}).update(per_task_dict)
        return flat

    def _save_predictions_csv(self, train_records, valid_records, test_records):
        import pandas as pd
        if not self.artifact:
            return
        rows = []
        subsets = []
        for name, recs in (("train", train_records), ("valid", valid_records),
                           ("test", test_records)):
            if not recs:
                continue
            logits, kept = self._predict_logits(recs)
            probs = 1.0 / (1.0 + np.exp(-logits))
            for i, r in enumerate(kept):
                rows.append({
                    "mol_id": r.mol_id,
                    "smiles": r.smiles,
                    "true_value": r.target if not hasattr(r.target, "__len__")
                                  else list(map(float, np.asarray(r.target, dtype=float))),
                    "predicted_value": list(map(float, (probs[i] >= 0.5).astype(int))),
                    "predicted_score": list(map(float, probs[i])),
                    "subset": name,
                })
        if not rows:
            return
        df = pd.DataFrame(rows)
        df = standardize_molecule_predictions(df, self.config)
        path = self.artifact.pred_dir / "molecule_predictions.csv"
        df.to_csv(path, index=False)
        self.artifact.logger.info(f">>> Saved predictions to {path}")
