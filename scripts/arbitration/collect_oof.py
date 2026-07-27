"""Collect out-of-fold (OOF) expert predictions for the Evidence Arbitration pipeline.

Run a single expert (e.g. ``pdv_rf``) on a single OGB dataset (e.g. ``lipo``)
with K-fold CV over the OGB train split, then refit on the full train split
and predict valid/test. Drops one ``evidence/{dataset}/{expert}_seed{S}.npz``
that the downstream ``EvidenceFeatures`` featurizer and
``EvidenceArbitration`` router consume.

The OOF prediction step prevents the router from learning from expert
predictions on molecules used to fit those experts.

Output format (one npz per (dataset, expert, seed) tuple):

    {
        "split_tag":   array of "train"/"valid"/"test" per molecule,
        "mol_id":      array of mol-ID strings (matches OGB row order),
        "pred":        (N, T)  predicted value (regression) or probability (cls),
        "uncertainty": (N, T)  entropy (cls) or tree variance (reg),
    }

T = number of endpoints (1 for single-task; up to 617 for ToxCast).

Usage::

    python scripts/arbitration/collect_oof.py \
        --dataset lipo --expert pdv_rf --seed 42 --k 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import KFold

# Make `src` importable when this script is run directly.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.component_discovery import ComponentDiscovery  # noqa: E402
from src.core.registry import DATASETS, FEATURIZERS, MODELS  # noqa: E402
from src.data.structures import DataRecord  # noqa: E402
from src.models.unimol_wrapper import (  # noqa: E402
    UNIMOL_INTERNAL_VALIDATION_FRACTION,
    UNIMOL_INTERNAL_VALIDATION_POLICY,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("collect_oof")


def _unimol_protocol_code_sha256() -> str:
    """Bind formal Uni-Mol evidence to the exact local protocol sources."""
    digest = hashlib.sha256()
    protocol_sources = (
        ROOT / "src" / "models" / "unimol_wrapper.py",
        Path(__file__).resolve(),
        ROOT / "src" / "data" / "ogb_loader.py",
        ROOT / "scripts" / "arbitration" / "aggregate_oof_folds.py",
    )
    for path in protocol_sources:
        payload = path.read_bytes()
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(payload)
        digest.update(b"\0")
    return digest.hexdigest()


def _unimol_protocol_metadata(effective_model_seed: int) -> dict:
    return {
        "missing_label_policy": "mask_nonbinary_targets_v1",
        "loss_name": "masked_focal",
        "internal_validation_policy": UNIMOL_INTERNAL_VALIDATION_POLICY,
        "internal_validation_fraction": UNIMOL_INTERNAL_VALIDATION_FRACTION,
        "internal_validation_seed": int(effective_model_seed),
        "protocol_code_sha256": _unimol_protocol_code_sha256(),
    }


# ----------------------------------------------------------------------------
# Expert registry — each entry tells us how to (a) featurize and (b) build the
# sklearn template estimator. New experts plug in here.
# ----------------------------------------------------------------------------

EXPERT_SPECS: Dict[str, Dict] = {
    "pdv_rf": {
        "kind": "sklearn",
        "featurizer": {"type": "PDV", "params": {"exclude_3d": True}},
        "regressor": lambda seed: RandomForestRegressor(
            n_estimators=500, n_jobs=-1, random_state=seed
        ),
        "classifier": lambda seed: RandomForestClassifier(
            n_estimators=500, n_jobs=-1, class_weight="balanced", random_state=seed
        ),
    },
    "chemberta": {
        "kind": "dl",
        "featurizer": {
            "type": "ChemBERTaTokenizer",
            "params": {
                "auto_tokenizer": "models/huggingface/seyonec/PubChem10M_SMILES_BPE_450k",
                "max_smiles_len": 200,
                "padding": "max_length",
                "truncation": True,
                "local_files_only": True,
            },
        },
        # We call build({type, params}) so the parameters mirror the baseline yaml.
        "model_cfg": {
            "type": "BenchmarkTransformer",
            "params": {
                "auto_tokenizer": "models/huggingface/seyonec/PubChem10M_SMILES_BPE_450k",
                "freeze_core": False,
                "local_files_only": True,
                "use_safetensors": False,
                "out_channels": 1,
            },
        },
        # Training recipe — matches the existing ChemBERTa baseline yamls so the
        # OOF predictions are calibrated against the same backbone capacity.
        "train": {
            "lr": 2.0e-5,
            "epochs": 30,
            "batch_size": 32,
            "early_stopping_patience": 5,
        },
    },
    "afp": {
        "kind": "pyg",
        "featurizer": {"type": "MolGraph", "params": {"use_edges": True}},
        "model_cfg": {
            "type": "BenchmarkAFP",
            "params": {
                "in_channels": 36,
                "edge_dim": 6,
                "hidden_channels": 128,
                "num_layers": 4,
                "num_timesteps": 3,
                "dropout": 0.2,
                "out_channels": 1,
            },
        },
        "train": {
            "lr": 5.0e-4,
            "epochs": 100,
            "batch_size": 64,
            "early_stopping_patience": 30,
        },
    },
    "unimol": {
        "kind": "unimol",
        # UniMolWrapper takes raw SMILES from DataRecord.smiles; no token-level
        # featurization is needed. The framework still requires DataRecord.features
        # be non-None, so Identity stamps features = smiles.
        "featurizer": {"type": "Identity", "params": {}},
        # Hyperparameters mirror configs/baselines/unimol/*.yaml
        # so the per-fold OOF predictions are calibrated against the same recipe
        # the existing baseline numbers came from.
        "model_params": {
            "model_size": "84m",
            "epochs": 40,
            "lr": 1.0e-4,
            "batch_size": 8,
            "early_stopping": 5,
            "remove_hs": False,
            "use_cuda": True,
            "use_amp": True,
            "reuse_cached_fit": False,
        },
    },
}

# The public release exposes the four experts used by EAN in the paper.
PUBLIC_EXPERTS = ("chemberta", "afp", "unimol", "pdv_rf")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _split_records(records) -> Tuple[List[DataRecord], List[DataRecord], List[DataRecord]]:
    train, valid, test = [], [], []
    for r in records:
        tag = (r.metadata or {}).get("split_tag", "unknown")
        if tag == "train":
            train.append(r)
        elif tag == "valid":
            valid.append(r)
        elif tag == "test":
            test.append(r)
    return train, valid, test


def _subsample_records(
    records: List[DataRecord],
    max_n: int,
    seed: int,
    stratify_label: bool = True,
) -> List[DataRecord]:
    """Stratified random subsample to ``max_n`` (or len(records) if smaller).

    For classification: stratify by positive/negative label to preserve class balance.
    For regression: uniform random sample (stratified on label binarized at median).

    Used for hiv/muv where the full training set is too large for Uni-Mol OOF.
    Keeps downstream OOF well-defined as long as the held-out subset is still
    representative of the data distribution.
    """
    if max_n is None or max_n <= 0 or max_n >= len(records):
        return records
    rng = np.random.RandomState(seed)

    if not stratify_label:
        idx = rng.choice(len(records), size=max_n, replace=False)
        return [records[i] for i in sorted(idx.tolist())]

    # Try to stratify by a binary label.
    # For classification:
    #   - single-task: 0/1 based on target >= 0.5
    #   - multi-task: use proportion of positive labels (sum of 1s across tasks)
    # For regression: split by median (binarize at median of finite targets).
    finite_targets = []
    for rr in records:
        tt = np.atleast_1d(np.asarray(rr.target, dtype=float))
        finite_tt = [float(x) for x in tt if np.isfinite(x)]
        if finite_tt:
            # For stratification, use mean of targets (works for both cls and reg)
            finite_targets.append(float(np.mean(finite_tt)))
    median = float(np.median(finite_targets)) if finite_targets else 0.5

    labels = []
    for r in records:
        t = np.atleast_1d(np.asarray(r.target, dtype=float))
        if t.size == 0 or not np.any(np.isfinite(t)):
            labels.append(-1)  # missing
        else:
            # Use mean of finite targets for stratification
            # For binary multi-task: high-mean = more positive tasks
            finite_vals = [float(x) for x in t if np.isfinite(x)]
            labels.append(int(np.mean(finite_vals) >= median))
    labels = np.asarray(labels)
    classes = np.unique(labels)

    selected = []
    for c in classes:
        idx_c = np.where(labels == c)[0]
        if len(idx_c) == 0:
            continue
        n_take = max(1, int(round(max_n * len(idx_c) / len(labels))))
        n_take = min(n_take, len(idx_c))
        chosen = rng.choice(idx_c, size=n_take, replace=False)
        selected.extend(int(i) for i in chosen.tolist())

    # If underfilled (e.g. rare classes collapsed), top up randomly.
    if len(selected) < max_n:
        already = set(selected)
        rest = [i for i in range(len(records)) if i not in already]
        n_more = max_n - len(selected)
        if rest:
            extra = rng.choice(len(rest), size=min(n_more, len(rest)), replace=False)
            selected.extend(int(rest[i]) for i in extra.tolist())

    selected = sorted(selected[:max_n])
    return [records[i] for i in selected]


def _stack_features(records: List[DataRecord]) -> np.ndarray:
    """Stack featurized records into a (N, D) float32 array; fill NaN/inf with 0."""
    feats = np.stack([np.asarray(r.features, dtype=np.float32) for r in records])
    if not np.all(np.isfinite(feats)):
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


def _stack_targets(records: List[DataRecord]) -> np.ndarray:
    """Stack targets into a (N, T) float32 array, where T is number of endpoints."""
    arr = np.array(
        [np.atleast_1d(np.asarray(r.target, dtype=float)) for r in records]
    )
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr.astype(np.float32)


def _entropy_binary(p: np.ndarray) -> np.ndarray:
    """Binary entropy, normalized to [0, 1] by log(2)."""
    # Keep the clipping effective after float32 model outputs are promoted.
    # With eps=1e-12, float32 can round 1-eps back to 1 and log(0) leaks NaN.
    eps = 1e-7
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    return (-p * np.log(p) - (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)
def _validate_unimol_evidence_arrays(
    pred: np.ndarray,
    unc: np.ndarray,
    *,
    n_rows: int,
    n_tasks: int,
    context: str,
) -> None:
    """Fail closed on malformed or collapsed Uni-Mol classification evidence."""
    pred = np.asarray(pred)
    unc = np.asarray(unc)
    expected = (int(n_rows), int(n_tasks))
    if pred.shape != expected or unc.shape != expected:
        raise RuntimeError(
            f"{context}: expected pred/unc shape {expected}, "
            f"got {pred.shape}/{unc.shape}"
        )
    if not np.isfinite(pred).all() or not np.isfinite(unc).all():
        raise RuntimeError(f"{context}: non-finite prediction or uncertainty")
    if np.any((pred < 0.0) | (pred > 1.0)):
        raise RuntimeError(f"{context}: classification prediction outside [0,1]")
    if np.any((unc < 0.0) | (unc > 1.0)):
        raise RuntimeError(f"{context}: classification uncertainty outside [0,1]")

    collapsed_tasks = np.flatnonzero(np.max(pred, axis=0) < 1.0e-4).tolist()
    if collapsed_tasks:
        raise RuntimeError(
            f"{context}: near-zero prediction collapse in task indices "
            f"{collapsed_tasks}; refusing to persist evidence"
        )
    constant_tasks = np.flatnonzero(np.ptp(pred, axis=0) == 0.0).tolist()
    if constant_tasks:
        raise RuntimeError(
            f"{context}: constant prediction columns {constant_tasks}; "
            "refusing to persist evidence"
        )

    expected_unc = _entropy_binary(pred)
    max_unc_error = float(np.max(np.abs(expected_unc - unc)))
    if max_unc_error > 1.0e-5:
        raise RuntimeError(
            f"{context}: uncertainty is not binary entropy; "
            f"max_abs_error={max_unc_error:.3e}"
        )





def _sanitize_evidence_arrays(pred: np.ndarray, unc: np.ndarray, task_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure saved evidence is finite.

    A few graph/DL edge cases can leave uncertainty undefined for individual
    molecules. For classification, neutral probability is 0.5 and maximum
    normalized entropy is 1.0. For regression, keep the existing convention of
    zero uncertainty when no better estimate exists.
    """
    pred_fill = 0.5 if task_type == "classification" else 0.0
    unc_fill = 1.0 if task_type == "classification" else 0.0
    pred = np.nan_to_num(pred, nan=pred_fill, posinf=pred_fill, neginf=pred_fill).astype(np.float32)
    unc = np.nan_to_num(unc, nan=unc_fill, posinf=unc_fill, neginf=unc_fill).astype(np.float32)
    return pred, unc


def _rf_regressor_uncertainty(rf: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """Per-sample tree-prediction variance, normalized by max so it sits in [0, 1].

    Returns shape (N,).
    """
    if not hasattr(rf, "estimators_") or not rf.estimators_:
        return np.zeros(X.shape[0], dtype=np.float32)
    tree_preds = np.stack([est.predict(X) for est in rf.estimators_], axis=0)  # (T, N)
    var = tree_preds.var(axis=0)
    if var.max() > 0:
        var = var / var.max()
    return var.astype(np.float32)


# ----------------------------------------------------------------------------
# Core OOF routine for sklearn-style experts (RF, GBM, SVM, KNN)
# ----------------------------------------------------------------------------


def _fit_predict_sklearn(
    template: object,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_query: np.ndarray,
    task_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train one estimator per endpoint (NaN-masked) and predict on X_query.

    Returns (pred, unc), each shape (N_query, T).
    """
    n_query = X_query.shape[0]
    n_tasks = y_tr.shape[1]
    pred = np.full((n_query, n_tasks), np.nan, dtype=np.float32)
    unc = np.full((n_query, n_tasks), np.nan, dtype=np.float32)

    for t in range(n_tasks):
        y_t = y_tr[:, t]
        mask = np.isfinite(y_t)
        if mask.sum() < 2 or (task_type == "classification" and len(np.unique(y_t[mask])) < 2):
            # Degenerate endpoint: leave NaN — downstream featurizer will fill 0.
            continue

        est = clone(template)
        if task_type == "classification":
            est.fit(X_tr[mask], y_t[mask].astype(int))
            proba = est.predict_proba(X_query)
            # Take positive-class probability.
            p1 = proba[:, 1] if proba.shape[1] == 2 else proba.max(axis=1)
            pred[:, t] = p1
            unc[:, t] = _entropy_binary(p1)
        else:
            est.fit(X_tr[mask], y_t[mask])
            pred[:, t] = est.predict(X_query).astype(np.float32)
            if isinstance(est, RandomForestRegressor):
                unc[:, t] = _rf_regressor_uncertainty(est, X_query)
            else:
                unc[:, t] = 0.0

    return pred, unc


# ----------------------------------------------------------------------------
# Deep-learning expert path — used for ChemBERTa (and future BenchmarkTransformer
# variants). We avoid the full DLArrayTrainer/artifact pipeline because we don't
# want K+1 log directories per (dataset, expert). The training loop is a stripped
# clone of DLArrayTrainer's, sharing the same loss + early-stopping recipe.
# ----------------------------------------------------------------------------


def _set_torch_seed(seed: int) -> None:
    import torch
    import random as _r
    _r.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _featurize_records_with_cfg(featurizer_cfg, records):
    """Fresh featurizer per call (matters for stateful ones like PDV)."""
    from copy import copy as shallow_copy
    recs = [shallow_copy(r) for r in records]
    for r in recs:
        r.features = None
    feat = FEATURIZERS.build(featurizer_cfg)
    return feat(recs)


def _fit_predict_dl_many(
    spec: Dict,
    train_records: List[DataRecord],
    query_record_sets: List[List[DataRecord]],
    task_type: str,
    seed: int,
    device: Optional[str] = None,
) -> List[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Train one DL expert and predict one or more query sets.

    Every returned ``(pred, unc, query_ids)`` tuple is produced from the same
    best early-stopping checkpoint. ``pred``/``unc`` have shape ``(N_query, T)``
    and ``query_ids`` gives the mol_id order matching their rows.

    Multi-task DL experts set ``out_channels`` from the training targets and use
    a masked loss for missing endpoint labels.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    _set_torch_seed(seed)

    # 1. Featurize train and all query sets independently.
    train_feat = _featurize_records_with_cfg(spec["featurizer"], train_records)
    query_sets = [
        _featurize_records_with_cfg(spec["featurizer"], records) if records else []
        for records in query_record_sets
    ]
    if not train_feat:
        raise RuntimeError("DL expert: train featurization yielded zero records")

    def _stack_dl_features(records):
        return np.stack([np.asarray(r.features) for r in records])

    def _stack_targets_dl(records):
        return np.array([
            np.atleast_1d(np.asarray(r.target, dtype=float)) for r in records
        ], dtype=np.float32).reshape(len(records), -1)

    X_train = _stack_dl_features(train_feat)  # int64 tokens
    y_train = _stack_targets_dl(train_feat)   # (N, T)

    n_tasks = y_train.shape[1]
    # Multi-task DL OOF: BCE/MSE is computed with NaN-masking. The DL model's
    # head outputs n_tasks logits/values per molecule. Used by Tox21/ToxCast.

    # 2. Determine device.
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_t = torch.device(device)
    logger.info(
        "DL expert: train_features=%s query_sets=%s device=%s task=%s",
        X_train.shape, [len(q) for q in query_sets], device, task_type,
    )

    # 3. Build model.
    model_cfg = dict(spec["model_cfg"])
    model_cfg["params"] = dict(model_cfg.get("params") or {})
    model_cfg["params"]["out_channels"] = n_tasks
    model = MODELS.build(model_cfg).to(device_t)
    model.train()

    train_cfg = spec.get("train", {})
    lr = float(train_cfg.get("lr", 2e-5))
    epochs = int(train_cfg.get("epochs", 30))
    batch_size = int(train_cfg.get("batch_size", 32))
    patience = int(train_cfg.get("early_stopping_patience", 5))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def _masked_loss(pred, yb, mb):
        if task_type == "classification":
            base = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, yb, reduction="none",
            )
        else:
            base = (pred - yb) ** 2
        denom = mb.sum().clamp(min=1.0)
        return (base * mb).sum() / denom

    # 4. Carve a small in-train validation slice for early stopping (10% by seed).
    rng = np.random.RandomState(seed)
    indices = np.arange(len(train_feat))
    rng.shuffle(indices)
    n_val = max(1, int(0.1 * len(indices)))
    val_idx = indices[:n_val]
    tr_idx = indices[n_val:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    mask_t = torch.tensor(np.isfinite(y_train).astype(np.float32), dtype=torch.float32)
    y_train_t = torch.nan_to_num(y_train_t, nan=0.0)  # safe to feed; mask before reduce

    train_loader = DataLoader(
        TensorDataset(X_train_t[tr_idx], y_train_t[tr_idx], mask_t[tr_idx]),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        TensorDataset(X_train_t[val_idx], y_train_t[val_idx], mask_t[val_idx]),
        batch_size=batch_size, shuffle=False,
    )

    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    for ep in range(epochs):
        model.train()
        for xb, yb, mb in train_loader:
            xb = xb.to(device_t)
            yb = yb.to(device_t)
            mb = mb.to(device_t)
            optimizer.zero_grad()
            pred = model(xb)
            loss = _masked_loss(pred, yb, mb)
            loss.backward()
            optimizer.step()

        # validation
        model.eval()
        with torch.no_grad():
            v_loss = 0.0
            v_n = 0
            for xb, yb, mb in val_loader:
                xb = xb.to(device_t); yb = yb.to(device_t); mb = mb.to(device_t)
                p = model(xb)
                v_loss += _masked_loss(p, yb, mb).item() * xb.size(0)
                v_n += xb.size(0)
            v_loss = v_loss / max(1, v_n)

        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        logger.debug("DL expert epoch %d/%d val=%.4f best=%.4f", ep + 1, epochs, v_loss, best_val)

        if no_improve >= patience:
            logger.info("DL expert: early stop at epoch %d (best val=%.4f)", ep + 1, best_val)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # 5. Predict every query set from the same restored best checkpoint.
    model.eval()
    results: List[Tuple[np.ndarray, np.ndarray, List[str]]] = []
    with torch.no_grad():
        for query_feat in query_sets:
            if not query_feat:
                results.append((
                    np.zeros((0, n_tasks), dtype=np.float32),
                    np.zeros((0, n_tasks), dtype=np.float32),
                    [],
                ))
                continue

            X_query = _stack_dl_features(query_feat)
            X_query_t = torch.tensor(X_query, dtype=torch.float32)
            pred_chunks: List[np.ndarray] = []
            for i in range(0, X_query_t.shape[0], batch_size):
                xb = X_query_t[i:i + batch_size].to(device_t)
                out = model(xb)
                pred_chunks.append(out.detach().cpu().numpy())
            raw = np.concatenate(pred_chunks, axis=0)  # raw logit or value

            if task_type == "classification":
                # Sigmoid → probability; entropy → uncertainty (per endpoint).
                prob = 1.0 / (1.0 + np.exp(-raw))
                pred = prob.astype(np.float32)
                unc = np.stack(
                    [_entropy_binary(pred[:, t]) for t in range(n_tasks)], axis=1,
                ).astype(np.float32)
            else:
                pred = raw.astype(np.float32)
                # Single forward pass: no useful per-mol unc signal. Set to zero —
                # the router still receives the raw prediction.
                unc = np.zeros_like(pred, dtype=np.float32)

            results.append((pred, unc, [r.mol_id for r in query_feat]))

    # Free GPU memory between folds.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _fit_predict_dl(
    spec: Dict,
    train_records: List[DataRecord],
    query_records: List[DataRecord],
    task_type: str,
    seed: int,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Train a DL expert and predict one query set."""
    return _fit_predict_dl_many(
        spec, train_records, [query_records], task_type, seed, device,
    )[0]


# ----------------------------------------------------------------------------
# PyG graph expert path — used for GCN/GAT/MPNN/AFP-style graph experts.
# It mirrors the DL tensor expert path, but batches PyG Data objects and calls
# the benchmark GNN wrapper directly. Outputs the same evidence schema as every
# other expert: OOF train predictions plus full-train valid/test predictions.
# ----------------------------------------------------------------------------


def _featurize_graph_records(featurizer_cfg, records):
    """Return featurized DataRecords with PyG Data in ``record.features``."""
    from copy import copy as shallow_copy
    recs = [shallow_copy(r) for r in records]
    for r in recs:
        r.features = None
    feat = FEATURIZERS.build(featurizer_cfg)
    return feat(recs)


def _fit_predict_pyg_many(
    spec: Dict,
    train_records: List[DataRecord],
    query_record_sets: List[List[DataRecord]],
    task_type: str,
    seed: int,
    device: Optional[str] = None,
) -> List[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Train one PyG graph expert and predict one or more query sets.

    This preserves the evidence contract for final valid/test prediction: both
    splits come from the same full-train checkpoint instead of two separately
    trained models.
    """
    import torch
    from torch_geometric.loader import DataLoader as PygDataLoader

    _set_torch_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_t = torch.device(device)

    train_feat = _featurize_graph_records(spec["featurizer"], train_records)
    query_sets = [
        _featurize_graph_records(spec["featurizer"], records) if records else []
        for records in query_record_sets
    ]
    if not train_feat:
        raise RuntimeError("PyG expert: train featurization yielded zero records")

    y_train = np.array([
        np.atleast_1d(np.asarray(r.target, dtype=float)) for r in train_feat
    ], dtype=np.float32)
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)
    n_tasks = y_train.shape[1]

    model_cfg = dict(spec["model_cfg"])
    model_cfg["params"] = dict(model_cfg.get("params") or {})
    model_cfg["params"]["out_channels"] = n_tasks
    model = MODELS.build(model_cfg)
    torch_model = model.model if hasattr(model, "model") else model
    torch_model.to(device_t)

    train_cfg = spec.get("train", {})
    lr = float(train_cfg.get("lr", 5e-4))
    epochs = int(train_cfg.get("epochs", 100))
    batch_size = int(train_cfg.get("batch_size", 64))
    patience = int(train_cfg.get("early_stopping_patience", 30))
    optimizer = torch.optim.Adam(torch_model.parameters(), lr=lr)

    def _masked_loss(pred, yb):
        if yb.ndim == 1:
            yb = yb.reshape(-1, 1)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        mb = torch.isfinite(yb).float()
        yb = torch.nan_to_num(yb.float(), nan=0.0)
        if task_type == "classification":
            base = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, yb, reduction="none",
            )
        else:
            base = (pred - yb) ** 2
        return (base * mb).sum() / mb.sum().clamp(min=1.0)

    def _forward(batch):
        batch = batch.to(device_t)
        out = model(batch)
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        return out, batch.y.to(device_t)

    rng = np.random.RandomState(seed)
    idx = np.arange(len(train_feat))
    rng.shuffle(idx)
    n_val = max(1, int(0.1 * len(idx)))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    tr_records = [train_feat[i] for i in tr_idx]
    val_records = [train_feat[i] for i in val_idx]

    train_loader = PygDataLoader(
        [r.features for r in tr_records],
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = PygDataLoader(
        [r.features for r in val_records],
        batch_size=batch_size,
        shuffle=False,
    )

    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    logger.info(
        "PyG expert: train_graphs=%d query_sets=%s n_tasks=%d device=%s task=%s",
        len(train_feat), [len(q) for q in query_sets], n_tasks, device, task_type,
    )

    for ep in range(epochs):
        torch_model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            pred, yb = _forward(batch)
            loss = _masked_loss(pred, yb)
            loss.backward()
            optimizer.step()

        torch_model.eval()
        with torch.no_grad():
            v_loss = 0.0
            v_n = 0
            for batch in val_loader:
                pred, yb = _forward(batch)
                loss = _masked_loss(pred, yb)
                batch_n = int(pred.shape[0])
                v_loss += loss.item() * batch_n
                v_n += batch_n
            v_loss = v_loss / max(1, v_n)

        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.detach().clone().cpu() for k, v in torch_model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        logger.debug("PyG expert epoch %d/%d val=%.4f best=%.4f", ep + 1, epochs, v_loss, best_val)
        if no_improve >= patience:
            logger.info("PyG expert: early stop at epoch %d (best val=%.4f)", ep + 1, best_val)
            break

    if best_state is not None:
        torch_model.load_state_dict(best_state)

    results: List[Tuple[np.ndarray, np.ndarray, List[str]]] = []
    torch_model.eval()
    with torch.no_grad():
        for query_feat in query_sets:
            if not query_feat:
                results.append((
                    np.zeros((0, n_tasks), dtype=np.float32),
                    np.zeros((0, n_tasks), dtype=np.float32),
                    [],
                ))
                continue
            query_loader = PygDataLoader(
                [r.features for r in query_feat],
                batch_size=batch_size,
                shuffle=False,
            )
            chunks: List[np.ndarray] = []
            for batch in query_loader:
                pred, _ = _forward(batch)
                chunks.append(pred.detach().cpu().numpy())
            raw = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, n_tasks), dtype=np.float32)
            if task_type == "classification":
                prob = 1.0 / (1.0 + np.exp(-raw))
                pred = prob.astype(np.float32)
                unc = np.stack([_entropy_binary(pred[:, t]) for t in range(n_tasks)], axis=1).astype(np.float32)
            else:
                pred = raw.astype(np.float32)
                unc = np.zeros_like(pred, dtype=np.float32)
            results.append((pred, unc, [r.mol_id for r in query_feat]))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _fit_predict_pyg(
    spec: Dict,
    train_records: List[DataRecord],
    query_records: List[DataRecord],
    task_type: str,
    seed: int,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Train a PyG graph expert and predict one query set."""
    return _fit_predict_pyg_many(
        spec, train_records, [query_records], task_type, seed, device,
    )[0]


# ----------------------------------------------------------------------------
# Uni-Mol expert path — UniMolWrapper has a sklearn-like fit/predict API on
# raw SMILES (it generates ETKDG conformers internally). One temp dir per fold
# holds the weights; we delete it after predicting to avoid disk bloat from
# K+1 × ~400 MB Uni-Mol checkpoints.
# ----------------------------------------------------------------------------


def _fit_predict_unimol(
    spec: Dict,
    train_records: List[DataRecord],
    query_records: List[DataRecord],
    task_type: str,
    seed: int,
    cache_dir: Optional[object] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Train UniMolWrapper on ``train_records`` and predict one query set."""
    return _fit_predict_unimol_many(
        spec, train_records, [query_records], task_type, seed, cache_dir,
    )[0]


def _fit_predict_unimol_many(
    spec: Dict,
    train_records: List[DataRecord],
    query_record_sets: List[List[DataRecord]],
    task_type: str,
    seed: int,
    cache_dir: Optional[object] = None,
) -> List[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Train one Uni-Mol checkpoint and predict one or more query sets.

    This is primarily used for final valid/test prediction so both splits are
    produced by the same full-train checkpoint instead of two independent fits.
    """
    import shutil
    import tempfile

    # Identity featurizer -- UniMolWrapper reads .smiles, not .features, but the
    # framework guards against features=None elsewhere. Stamp a passthrough.
    from copy import copy as shallow_copy
    train_copy = [shallow_copy(r) for r in train_records]
    query_copies = [[shallow_copy(r) for r in records] for records in query_record_sets]
    for r in train_copy:
        r.features = r.smiles
    for query_copy in query_copies:
        for r in query_copy:
            r.features = r.smiles
    n_tasks = _stack_targets(train_records).shape[1]

    if cache_dir is not None:
        # Stable path: SDF survives across folds / reruns. Caller is
        # responsible for cleanup (we only delete checkpoint, see below).
        os.makedirs(str(cache_dir), exist_ok=True)
        save_path = str(cache_dir)
        logger.info(
            "Uni-Mol expert: using stable cache_dir=%s (SDF will be reused "
            "across folds / reruns)", save_path,
        )
    else:
        save_path = tempfile.mkdtemp(prefix=f"unimol_oof_seed{seed}_")
        logger.info(
            "Uni-Mol expert: using ephemeral save_path=%s (no cache)", save_path,
        )
    model_params = dict(spec["model_params"])
    model_params["task_type"] = task_type
    model_params["seed"] = seed
    model_params["save_path"] = save_path

    model_cfg = {"type": "UniMolWrapper", "params": model_params}
    logger.info(
        "Uni-Mol expert: training on %d records, querying %s (save_path=%s)",
        len(train_copy), [len(q) for q in query_copies], save_path,
    )

    try:
        model = MODELS.build(model_cfg)
        model.fit(train_copy)

        results: List[Tuple[np.ndarray, np.ndarray, List[str]]] = []
        for query_copy in query_copies:
            if not query_copy:
                results.append((
                    np.zeros((0, n_tasks), dtype=np.float32),
                    np.zeros((0, n_tasks), dtype=np.float32),
                    [],
                ))
                continue

            # predict_proba returns positive-class prob (cls) or raw values
            # (reg). predict applies a 0.5 threshold for cls; we want the
            # probability for the router, so use predict_proba in both branches.
            raw = model.predict_proba(query_copy)
            raw = np.asarray(raw, dtype=float)
            if raw.ndim == 1:
                raw = raw.reshape(-1, 1)

            if task_type == "classification":
                pred = raw.astype(np.float32)
                # Multi-task MUV/Tox21 need per-endpoint uncertainty, not the
                # old single-column entropy broadcast.
                unc = _entropy_binary(pred).astype(np.float32)
            else:
                pred = raw.astype(np.float32)
                unc = np.zeros_like(pred, dtype=np.float32)
            if task_type == "classification":
                _validate_unimol_evidence_arrays(
                    pred,
                    unc,
                    n_rows=len(query_copy),
                    n_tasks=n_tasks,
                    context=(
                        f"unimol seed={seed} query_rows={len(query_copy)}"
                    ),
                )


            query_ids = [r.mol_id for r in query_copy]
            results.append((pred, unc, query_ids))
        return results
    finally:
        # Clean up ONLY the per-fold checkpoint (~181MB x 5 folds is the real
        # disk consumer, not SDF). When ``cache_dir`` is provided, preserve
        # SDF/CSV so subsequent runs can reuse them; otherwise wipe the
        # ephemeral tmp dir entirely.
        if cache_dir is not None:
            try:
                save_p = Path(save_path)
                for f in save_p.glob("model_*.pth"):
                    f.unlink(missing_ok=True)
                logger.debug("Uni-Mol expert: cleared checkpoint(s) in %s", save_path)
            except Exception as exc:
                logger.warning(
                    "Failed to clean checkpoint in %s: %s (non-fatal)", save_path, exc,
                )
        else:
            try:
                shutil.rmtree(save_path, ignore_errors=True)
            except Exception as exc:
                logger.warning("Failed to clean Uni-Mol tmp dir %s: %s", save_path, exc)
        # Best-effort GPU cleanup between folds.
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

# ----------------------------------------------------------------------------
# Featurizer plumbing — PDV needs the train/valid/test fit-transform pattern,
# while Morgan is stateless. We standardize by *always* fitting on
# train-records (per fold), then transforming valid/test.
# ----------------------------------------------------------------------------


def _build_fold_features(
    featurizer_cfg: Dict,
    train_records: List[DataRecord],
    other_records: List[DataRecord],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build features for (train, other) under a fresh featurizer fitted on train.

    PDV's ``__call__`` mutates records in place: it stores ``record.features``.
    To run multi-pass (k-fold), we deep-copy DataRecords first.
    """
    from copy import copy as shallow_copy

    train_copy = [shallow_copy(r) for r in train_records]
    other_copy = [shallow_copy(r) for r in other_records]
    for r in train_copy:
        r.features = None
    for r in other_copy:
        r.features = None

    featurizer = FEATURIZERS.build(featurizer_cfg)
    train_feat = featurizer(train_copy)
    other_feat = featurizer(other_copy) if other_copy else []
    X_train = _stack_features(train_feat)
    X_other = _stack_features(other_feat) if other_feat else np.zeros((0, X_train.shape[1]), dtype=np.float32)

    # Map back from featurized records to original record indices via mol_id —
    # featurizers may drop records on SMILES parse failure.
    train_ids = {r.mol_id for r in train_feat}
    other_ids = {r.mol_id for r in other_feat}
    return X_train, X_other, train_ids, other_ids


def _build_features_once(
    featurizer_cfg: Dict,
    train_records: List[DataRecord],
    valid_records: List[DataRecord],
    test_records: List[DataRecord],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, set, set, set]:
    """Run the featurizer once with fit-on-train semantics for the FINAL pass."""
    from copy import copy as shallow_copy

    train_copy = [shallow_copy(r) for r in train_records]
    valid_copy = [shallow_copy(r) for r in valid_records]
    test_copy = [shallow_copy(r) for r in test_records]
    for r in train_copy + valid_copy + test_copy:
        r.features = None

    featurizer = FEATURIZERS.build(featurizer_cfg)
    train_feat = featurizer(train_copy)
    valid_feat = featurizer(valid_copy) if valid_copy else []
    test_feat = featurizer(test_copy) if test_copy else []

    X_train = _stack_features(train_feat)
    X_valid = _stack_features(valid_feat) if valid_feat else np.zeros((0, X_train.shape[1]), dtype=np.float32)
    X_test = _stack_features(test_feat) if test_feat else np.zeros((0, X_train.shape[1]), dtype=np.float32)

    return (
        X_train,
        X_valid,
        X_test,
        {r.mol_id for r in train_feat},
        {r.mol_id for r in valid_feat},
        {r.mol_id for r in test_feat},
    )


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------


def run_collect(
    dataset: str,
    expert: str,
    seed: int,
    k: int = 5,
    out_dir: str = "evidence",
    task_type: Optional[str] = None,
    target_cols: Optional[List[str]] = None,
    rf_n_estimators: Optional[int] = None,
    fold_only: Optional[int] = None,
    final_only: bool = False,
    max_train_mols: Optional[int] = None,
    max_query_mols: Optional[int] = None,
    unimol_batch_size: Optional[int] = None,
    unimol_epochs: Optional[int] = None,
    unimol_lr: Optional[float] = None,
    unimol_early_stopping: Optional[int] = None,
    unimol_model_size: Optional[str] = None,
) -> Path:
    """Top-level routine — see module docstring for output format.

    Fold-parallel mode (added 2026-06-22):
      * ``fold_only=N`` (0-indexed): runs only the N-th K-fold and writes the
        held-out predictions to ``{ds}/{expert}_seed{sd}_fold{N}.npz``. Skips
        the full-train fit. Use this to parallelize the K folds across GPUs.
      * ``final_only=True``: skips the K-fold loop and only does the full-train
        fit (valid+test predictions). Writes ``{ds}/{expert}_seed{sd}_final.npz``.
      * Both None/False (default): runs the full pipeline and writes the
        canonical ``{ds}/{expert}_seed{sd}.npz``.

    Use ``scripts/arbitration/aggregate_oof_folds.py`` to combine the K fold
    files + 1 final file into the canonical npz format.
    """

    # Auto-discover registries (idempotent).
    ComponentDiscovery("src").discover_all()

    if expert not in EXPERT_SPECS:
        raise ValueError(
            f"Unknown expert '{expert}'. Available: {list(EXPERT_SPECS.keys())}"
        )
    spec = EXPERT_SPECS[expert]

    # CLI override for RF tree count — speeds up high-endpoint multi-task OOF
    # (ToxCast has 617 endpoints, full-500 trees per endpoint is too slow).
    if rf_n_estimators is not None and spec.get("kind") == "sklearn":
        spec = dict(spec)
        seed_capture = seed
        n_est = int(rf_n_estimators)

        def _make_regressor(s):
            return RandomForestRegressor(
                n_estimators=n_est, n_jobs=-1, random_state=s,
            )

        def _make_classifier(s):
            return RandomForestClassifier(
                n_estimators=n_est, n_jobs=-1, class_weight="balanced",
                random_state=s,
            )
        spec["regressor"] = _make_regressor
        spec["classifier"] = _make_classifier
        logger.info("CLI override: RF n_estimators=%d", n_est)

    if spec.get("kind") == "unimol" and any(
        v is not None
        for v in (
            unimol_batch_size,
            unimol_epochs,
            unimol_lr,
            unimol_early_stopping,
            unimol_model_size,
        )
    ):
        spec = dict(spec)
        model_params = dict(spec.get("model_params") or {})
        if unimol_batch_size is not None:
            model_params["batch_size"] = int(unimol_batch_size)
        if unimol_epochs is not None:
            model_params["epochs"] = int(unimol_epochs)
        if unimol_lr is not None:
            model_params["lr"] = float(unimol_lr)
        if unimol_early_stopping is not None:
            model_params["early_stopping"] = int(unimol_early_stopping)
        if unimol_model_size is not None:
            model_params["model_size"] = str(unimol_model_size)
        spec["model_params"] = model_params
        logger.info("CLI override: Uni-Mol model_params=%s", model_params)

    # ---- 1. Load OGB dataset with frozen scaffold split -------------------
    dataset_cfg_params = {"name": dataset}
    if task_type:
        dataset_cfg_params["task_type"] = task_type
    if target_cols:
        dataset_cfg_params["target_cols"] = target_cols
    loader = DATASETS.build({"type": "OGBMolBenchmark", "params": dataset_cfg_params})
    mol_dataset = loader.load()
    records = mol_dataset.records

    # Use the canonical OGB short name (e.g. lipo -> lipophilicity) for the
    # output directory so downstream featurizer paths are unambiguous.
    canonical_name = getattr(loader, "short_name", dataset)

    resolved_task = task_type or loader.task_type
    logger.info(
        "Dataset %s loaded: %d records (task_type=%s)",
        dataset, len(records), resolved_task,
    )

    train_records, valid_records, test_records = _split_records(records)
    logger.info(
        "Split sizes -- train=%d valid=%d test=%d",
        len(train_records), len(valid_records), len(test_records),
    )
    if not train_records:
        raise RuntimeError(f"OGB dataset '{dataset}' yielded no train records.")

    # Optional: subsample train to bound Uni-Mol OOF runtime on huge datasets
    # (hiv=41k, muv=93k mols). Stratified-by-label so the router still sees a
    # class-balanced signal. Subsampled-out mols are NOT in the evidence npz —
    # the router's reliability head is fit on the OOF subset, but EAN evaluates
    # the router on the FULL valid/test sets since reliability is a per-expert
    # property, not per-molecule. (See Section 4 of the paper.)
    if max_train_mols is not None and max_train_mols > 0 and len(train_records) > max_train_mols:
        sub_train = _subsample_records(train_records, max_train_mols, seed=seed)
        logger.info(
            "Subsampled train: %d -> %d (max_train_mols=%d, stratified by label)",
            len(train_records), len(sub_train), max_train_mols,
        )
        train_records = sub_train
    if max_query_mols is not None and max_query_mols > 0:
        for tag_name, recs in [("valid", valid_records), ("test", test_records)]:
            if len(recs) > max_query_mols:
                sub = _subsample_records(recs, max_query_mols, seed=seed + 1)
                logger.info(
                    "Subsampled %s: %d -> %d (max_query_mols=%d)",
                    tag_name, len(recs), len(sub), max_query_mols,
                )
                if tag_name == "valid":
                    valid_records = sub
                else:
                    test_records = sub

    # ---- 2. K-fold OOF predictions on the TRAIN split ---------------------
    train_ids = [r.mol_id for r in train_records]
    y_train_full = _stack_targets(train_records)
    n_tasks = y_train_full.shape[1]

    oof_pred = np.full((len(train_records), n_tasks), np.nan, dtype=np.float32)
    oof_unc = np.full((len(train_records), n_tasks), np.nan, dtype=np.float32)

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    indices = np.arange(len(train_records))

    kind = spec.get("kind", "sklearn")

    if kind == "sklearn":
        builder = spec["regressor"] if resolved_task == "regression" else spec["classifier"]
        template = builder(seed)
    else:
        template = None  # DL experts use the spec directly.

    # Output dir + canonical naming — needed for fold-parallel partial writes too.
    out_dir_p = Path(out_dir) / canonical_name
    out_dir_p.mkdir(parents=True, exist_ok=True)

    # Stable Uni-Mol conformer cache dir. Uni-Mol's conf_cache_level=1 will
    # write SDF here on first run; subsequent runs (same dataset + seed) read
    # the SDF and skip ETKDG generation (saves ~30-60 min/fold).
    # Lives inside evidence/{dataset}/ so it survives tmp wipe + cross-fold
    # reuse. Leading '.' makes it skippable by file globs that target npz only.
    unimol_cache_dir = out_dir_p / f".unimol_cache_seed{seed}"
    if kind == "unimol":
        unimol_cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Uni-Mol conformer cache dir: %s (~25MB SDF per (dataset, seed))",
            unimol_cache_dir,
        )

    # Fold-parallel mode: skip everything except the requested fold.
    if final_only:
        logger.info("final_only=True: skipping K-fold loop")
        kfold_iter = []
    elif fold_only is not None:
        if not 0 <= fold_only < k:
            raise ValueError(f"fold_only must be in [0, {k}); got {fold_only}")
        all_folds = list(kf.split(indices))
        kfold_iter = [(fold_only, all_folds[fold_only])]
        logger.info("fold_only=%d: running only this fold of K=%d", fold_only, k)
    else:
        kfold_iter = list(enumerate(kf.split(indices)))

    fold_start = time.time()
    for fold_i, (tr_idx, vl_idx) in kfold_iter:
        logger.info(
            "[fold %d/%d] train=%d held-out=%d (expert=%s, dataset=%s)",
            fold_i + 1, k, len(tr_idx), len(vl_idx), expert, dataset,
        )
        fold_train = [train_records[i] for i in tr_idx]
        fold_held = [train_records[i] for i in vl_idx]

        if kind == "sklearn":
            X_tr, X_held, tr_ok_ids, held_ok_ids = _build_fold_features(
                spec["featurizer"], fold_train, fold_held,
            )
            y_tr_aligned = np.array([
                np.atleast_1d(np.asarray(r.target, dtype=float))
                for r in fold_train if r.mol_id in tr_ok_ids
            ], dtype=np.float32)
            if y_tr_aligned.ndim == 1:
                y_tr_aligned = y_tr_aligned.reshape(-1, 1)
            pred, unc = _fit_predict_sklearn(
                template, X_tr, y_tr_aligned, X_held, resolved_task,
            )
            held_id_order = [r.mol_id for r in fold_held if r.mol_id in held_ok_ids]
        elif kind == "dl":
            # Deep-learning expert. Use a different fold-seed to decorrelate folds.
            pred, unc, held_id_order = _fit_predict_dl(
                spec, fold_train, fold_held, resolved_task, seed=seed + fold_i,
            )
        elif kind == "pyg":
            pred, unc, held_id_order = _fit_predict_pyg(
                spec, fold_train, fold_held, resolved_task, seed=seed + fold_i,
            )
        elif kind == "unimol":
            pred, unc, held_id_order = _fit_predict_unimol(
                spec, fold_train, fold_held, resolved_task, seed=seed + fold_i,
                cache_dir=unimol_cache_dir,
            )
        else:
            raise ValueError(f"Unknown expert kind: {kind!r}")

        # Map predictions back into the global oof arrays by mol_id.
        held_id_to_pred_idx = {mid: i for i, mid in enumerate(held_id_order)}
        for i, r in zip(vl_idx, fold_held):
            if r.mol_id in held_id_to_pred_idx:
                p_idx = held_id_to_pred_idx[r.mol_id]
                oof_pred[i] = pred[p_idx]
                oof_unc[i] = unc[p_idx]

    logger.info("K-fold OOF complete in %.1fs", time.time() - fold_start)

    # --- Fold-parallel partial output: save just this fold's held-out preds ---
    if fold_only is not None:
        fold_path = out_dir_p / f"{expert}_seed{seed}_fold{fold_only}.npz"
        # Save only the rows for this fold's held-out indices (mol_id-indexed)
        _, vl_idx = list(kf.split(indices))[fold_only]
        held_mol_ids = [train_records[i].mol_id for i in vl_idx]
        held_pred = oof_pred[vl_idx]
        held_unc = oof_unc[vl_idx]
        if kind == "unimol" and resolved_task == "classification":
            _validate_unimol_evidence_arrays(held_pred, held_unc, n_rows=len(held_mol_ids), n_tasks=n_tasks, context=f"unimol seed={seed} fold={fold_only}")
        held_pred, held_unc = _sanitize_evidence_arrays(held_pred, held_unc, resolved_task)
        np.savez(
            fold_path,
            mol_id=np.array(held_mol_ids),
            pred=held_pred,
            uncertainty=held_unc,
            meta=json.dumps({
                "dataset": dataset, "expert": expert, "seed": seed,
                "k": k, "fold_i": fold_only, "task_type": resolved_task,
                "n_tasks": n_tasks, "partial": "fold",
                "effective_model_seed": seed + fold_only,
                **(
                    _unimol_protocol_metadata(seed + fold_only)
                    if kind == "unimol" and resolved_task == "classification"
                    else {"missing_label_policy": None, "loss_name": None}
                ),
            }),
        )
        logger.info("Saved fold-%d partial to %s", fold_only, fold_path)
        return fold_path

    # ---- 3. Refit on full train, predict valid + test ---------------------
    full_start = time.time()

    if kind == "sklearn":
        X_train_full, X_valid_full, X_test_full, train_ok, valid_ok, test_ok = (
            _build_features_once(
                spec["featurizer"], train_records, valid_records, test_records,
            )
        )
        y_train_aligned = np.array([
            np.atleast_1d(np.asarray(r.target, dtype=float))
            for r in train_records if r.mol_id in train_ok
        ], dtype=np.float32)
        if y_train_aligned.ndim == 1:
            y_train_aligned = y_train_aligned.reshape(-1, 1)

        pred_v, unc_v = _fit_predict_sklearn(
            template, X_train_full, y_train_aligned, X_valid_full, resolved_task,
        ) if len(valid_records) else (
            np.zeros((0, n_tasks), dtype=np.float32),
            np.zeros((0, n_tasks), dtype=np.float32),
        )
        pred_t, unc_t = _fit_predict_sklearn(
            template, X_train_full, y_train_aligned, X_test_full, resolved_task,
        ) if len(test_records) else (
            np.zeros((0, n_tasks), dtype=np.float32),
            np.zeros((0, n_tasks), dtype=np.float32),
        )
        valid_id_order = [r.mol_id for r in valid_records if r.mol_id in valid_ok]
        test_id_order = [r.mol_id for r in test_records if r.mol_id in test_ok]
    elif kind == "dl":
        # Deep-learning final-train: one full-train best checkpoint predicts
        # valid and test sequentially, preserving the shared-checkpoint protocol.
        (
            (pred_v, unc_v, valid_id_order),
            (pred_t, unc_t, test_id_order),
        ) = _fit_predict_dl_many(
            spec, train_records, [valid_records, test_records], resolved_task,
            seed=seed,
        )
    elif kind == "pyg":
        (pred_v, unc_v, valid_id_order), (pred_t, unc_t, test_id_order) = _fit_predict_pyg_many(
            spec, train_records, [valid_records, test_records], resolved_task, seed=seed,
        )
    elif kind == "unimol":
        # Uni-Mol final-train: one full-train checkpoint predicts valid and test.
        # This avoids training the large model twice for MUV/HIV final partials.
        (pred_v, unc_v, valid_id_order), (pred_t, unc_t, test_id_order) = _fit_predict_unimol_many(
            spec, train_records, [valid_records, test_records], resolved_task,
            seed=seed, cache_dir=unimol_cache_dir,
        )
    else:
        raise ValueError(f"Unknown expert kind: {kind!r}")

    logger.info("Full-train fit + valid/test predict in %.1fs", time.time() - full_start)

    # Map valid/test predictions back to record order by mol_id.
    valid_pred = np.full((len(valid_records), n_tasks), np.nan, dtype=np.float32)
    valid_unc = np.full((len(valid_records), n_tasks), np.nan, dtype=np.float32)
    valid_id_to_idx = {mid: i for i, mid in enumerate(valid_id_order)}
    for i, r in enumerate(valid_records):
        j = valid_id_to_idx.get(r.mol_id)
        if j is not None:
            valid_pred[i] = pred_v[j]
            valid_unc[i] = unc_v[j]

    test_pred = np.full((len(test_records), n_tasks), np.nan, dtype=np.float32)
    test_unc = np.full((len(test_records), n_tasks), np.nan, dtype=np.float32)
    test_id_to_idx = {mid: i for i, mid in enumerate(test_id_order)}
    for i, r in enumerate(test_records):
        j = test_id_to_idx.get(r.mol_id)
        if j is not None:
            test_pred[i] = pred_t[j]
            test_unc[i] = unc_t[j]

    # --- Fold-parallel final partial: save only valid+test predictions ---
    if final_only:
        final_path = out_dir_p / f"{expert}_seed{seed}_final.npz"
        if kind == "unimol" and resolved_task == "classification":
            _validate_unimol_evidence_arrays(valid_pred, valid_unc, n_rows=len(valid_records), n_tasks=n_tasks, context=f"unimol seed={seed} final-valid")
            _validate_unimol_evidence_arrays(test_pred, test_unc, n_rows=len(test_records), n_tasks=n_tasks, context=f"unimol seed={seed} final-test")
        valid_pred, valid_unc = _sanitize_evidence_arrays(valid_pred, valid_unc, resolved_task)
        test_pred, test_unc = _sanitize_evidence_arrays(test_pred, test_unc, resolved_task)
        np.savez(
            final_path,
            valid_mol_id=np.array([r.mol_id for r in valid_records]),
            test_mol_id=np.array([r.mol_id for r in test_records]),
            valid_pred=valid_pred, valid_unc=valid_unc,
            test_pred=test_pred, test_unc=test_unc,
            meta=json.dumps({
                "dataset": dataset, "expert": expert, "seed": seed,
                "k": k, "task_type": resolved_task,
                "n_tasks": n_tasks, "partial": "final",
                "effective_model_seed": seed,
                **(
                    _unimol_protocol_metadata(seed)
                    if kind == "unimol" and resolved_task == "classification"
                    else {"missing_label_policy": None, "loss_name": None}
                ),
            }),
        )
        logger.info("Saved final-only partial to %s", final_path)
        return final_path

    # ---- 4. Assemble and persist ------------------------------------------
    all_split_tags = (
        ["train"] * len(train_records)
        + ["valid"] * len(valid_records)
        + ["test"] * len(test_records)
    )
    all_ids = train_ids + [r.mol_id for r in valid_records] + [r.mol_id for r in test_records]
    all_pred = np.concatenate([oof_pred, valid_pred, test_pred], axis=0)
    all_unc = np.concatenate([oof_unc, valid_unc, test_unc], axis=0)
    if kind == "unimol" and resolved_task == "classification":
        _validate_unimol_evidence_arrays(all_pred, all_unc, n_rows=len(all_ids), n_tasks=n_tasks, context=f"unimol seed={seed} canonical")
    all_pred, all_unc = _sanitize_evidence_arrays(all_pred, all_unc, resolved_task)

    out_path = out_dir_p / f"{expert}_seed{seed}.npz"
    np.savez(
        out_path,
        split_tag=np.array(all_split_tags),
        mol_id=np.array(all_ids),
        pred=all_pred,
        uncertainty=all_unc,
        meta=json.dumps({
            "dataset": dataset,
            "expert": expert,
            "seed": seed,
            "k": k,
            "task_type": resolved_task,
            "n_tasks": n_tasks,
            **(
                _unimol_protocol_metadata(seed)
                if kind == "unimol" and resolved_task == "classification"
                else {"missing_label_policy": None, "loss_name": None}
            ),
        }),
    )
    logger.info("Saved evidence to %s (shape pred=%s)", out_path, all_pred.shape)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Collect OOF expert predictions.")
    parser.add_argument("--dataset", required=True, help="OGB dataset name, e.g. lipo, esol, bbbp")
    parser.add_argument("--expert", required=True, choices=PUBLIC_EXPERTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5, help="K-fold CV (default 5)")
    parser.add_argument("--out-dir", default="evidence")
    parser.add_argument("--task-type", default=None,
                        help="Override OGB-loader-default task_type (regression|classification)")
    parser.add_argument("--target-cols", nargs="*", default=None,
                        help="Override target column list (multi-task only)")
    parser.add_argument("--rf-n-estimators", type=int, default=None,
                        help="Override default 500 RF trees for sklearn experts. "
                             "Use a smaller value (e.g. 100) on ToxCast scale.")
    parser.add_argument("--fold-i", type=int, default=None,
                        help="Fold-parallel mode: run only this 0-indexed fold and "
                             "save partial output to {ds}/{expert}_seed{sd}_fold{N}.npz")
    parser.add_argument("--final-only", action="store_true",
                        help="Skip K-fold; only do full-train fit + valid/test predict. "
                             "Save partial output to {ds}/{expert}_seed{sd}_final.npz")
    parser.add_argument("--max-train-mols", type=int, default=None,
                        help="Optional: subsample train split to at most this many "
                             "molecules (stratified by label). Use to bound Uni-Mol "
                             "OOF runtime on large datasets like hiv (41k) and "
                             "muv (93k). None = no subsampling.")
    parser.add_argument("--max-query-mols", type=int, default=None,
                        help="Optional: subsample valid/test splits each to at most "
                             "this many molecules. None = no subsampling.")
    parser.add_argument("--unimol-batch-size", type=int, default=None,
                        help="Override Uni-Mol batch_size for the unimol expert only.")
    parser.add_argument("--unimol-epochs", type=int, default=None,
                        help="Override Uni-Mol epochs for the unimol expert only.")
    parser.add_argument("--unimol-lr", type=float, default=None,
                        help="Override Uni-Mol learning rate for the unimol expert only.")
    parser.add_argument("--unimol-early-stopping", type=int, default=None,
                        help="Override Uni-Mol early_stopping for the unimol expert only.")
    parser.add_argument("--unimol-model-size", default=None,
                        help="Override Uni-Mol model_size, e.g. 84m or 164m.")
    args = parser.parse_args()
    if args.fold_i is not None and args.final_only:
        parser.error("--fold-i and --final-only are mutually exclusive")

    run_collect(
        dataset=args.dataset,
        expert=args.expert,
        seed=args.seed,
        k=args.k,
        out_dir=args.out_dir,
        task_type=args.task_type,
        target_cols=args.target_cols,
        rf_n_estimators=args.rf_n_estimators,
        fold_only=args.fold_i,
        final_only=args.final_only,
        max_train_mols=args.max_train_mols,
        max_query_mols=args.max_query_mols,
        unimol_batch_size=args.unimol_batch_size,
        unimol_epochs=args.unimol_epochs,
        unimol_lr=args.unimol_lr,
        unimol_early_stopping=args.unimol_early_stopping,
        unimol_model_size=args.unimol_model_size,
    )


if __name__ == "__main__":
    main()
