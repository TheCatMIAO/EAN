"""Uni-Mol 3D SE(3) Transformer wrapper for EAN.

Wraps DeepModeling's ``unimol_tools`` (high-level sklearn-like API) into the
project's ``BaseModel`` interface so Uni-Mol can be used as an expert
alongside PDV-RF, AFP, and ChemBERTa in the OGB MoleculeNet benchmark.

Design notes
------------
- ``unimol_tools.MolTrain`` does its own RDKit ETKDG conformer generation
  and pretrained-weight loading, so we don't need a separate
  ``Conformer3DFeaturizer``: we pass raw SMILES via DataFrame and Uni-Mol
  handles 3D internally. The featurizer in the yaml is therefore a no-op
  ``IdentityFeaturizer`` (added below).
- We use one Uni-Mol model per outer fit (``kfold=1``). Upstream Uni-Mol
  treats that setting as ``train == validation`` because an empty tuple is
  interpreted as all rows by NumPy. A project-local splitter patch therefore
  creates one deterministic 90/10 train-only holdout for checkpoint selection.
  The outer OGB valid/test rows remain untouched.
- For binary classification, ``MolPredict.predict`` returns positive-class
  probabilities; we expose them both via ``predict()`` (thresholded at 0.5)
  and ``predict_proba()`` (raw probability for ROC-AUC).

Yaml usage
----------
.. code-block:: yaml

    dataset:
      type: OGBMolBenchmark
      params:
        name: bbbp
        task_type: classification
    featurizer:
      type: Identity            # Uni-Mol does its own featurization
    splitter:
      type: PredefinedSplitter
      params:
        split_column: split_tag
    model:
      type: UniMolWrapper
      params:
        task_type: classification
        model_size: '84m'        # or '164m', '310m', '570m', '1.1B'
        epochs: 40
        lr: 1.0e-4
        batch_size: 16
    trainer:
      type: MLTrainer            # use ML-style trainer (fit + predict only)
      params:
        task_type: classification
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from typing import Any, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.core.registry import MODELS
from src.data.structures import DataRecord
from src.models.base import BaseModel


logger = logging.getLogger(__name__)


UNIMOL_INTERNAL_VALIDATION_POLICY = "deterministic_train_only_holdout_v1"
UNIMOL_INTERNAL_VALIDATION_FRACTION = 0.10


def _force_single_fold_internal_validation_once() -> None:
    """Give ``kfold=1`` one real, deterministic train-only validation split.

    ``unimol_tools.data.split.Splitter`` normally returns
    ``[(all_indices, ())]`` for one fold. Inside Uni-Mol, indexing a NumPy
    array with ``()`` returns the full array, so early stopping and checkpoint
    selection are performed on the same examples used for optimization.

    We retain one trained model (required by ``MolPredict``'s model_0 layout)
    while replacing only that special case with a seeded 90/10 partition.
    Multi-fold upstream behavior is left unchanged. The patch is project-local
    and idempotent; site-packages are not edited.
    """
    try:
        from unimol_tools.data.split import Splitter
    except ImportError:
        return

    if getattr(Splitter, "_mpp_internal_validation_patched", False):
        return

    original_split = Splitter.split

    def _patched_split(self, smiles, target=None, group=None, scaffolds=None, **params):
        if self.n_splits != 1:
            return original_split(
                self,
                smiles,
                target=target,
                group=group,
                scaffolds=scaffolds,
                **params,
            )

        if smiles is None and "atoms" in params:
            smiles = params["atoms"]
        n_rows = len(smiles)
        if n_rows < 2:
            raise ValueError(
                "UniMolWrapper requires at least two training rows to create "
                "an independent internal validation holdout"
            )

        n_valid = int(round(n_rows * UNIMOL_INTERNAL_VALIDATION_FRACTION))
        n_valid = min(n_rows - 1, max(1, n_valid))
        permutation = np.random.RandomState(int(self.seed)).permutation(n_rows)
        valid_idx = np.sort(permutation[:n_valid]).astype(np.int64, copy=False)
        train_idx = np.sort(permutation[n_valid:]).astype(np.int64, copy=False)
        logger.info(
            "UniMolWrapper: internal checkpoint split policy=%s seed=%d "
            "train=%d valid=%d (outer valid/test excluded)",
            UNIMOL_INTERNAL_VALIDATION_POLICY,
            int(self.seed),
            len(train_idx),
            len(valid_idx),
        )
        return [(train_idx, valid_idx)]

    Splitter.split = _patched_split
    Splitter._mpp_internal_validation_patched = True
    Splitter._mpp_internal_validation_policy = UNIMOL_INTERNAL_VALIDATION_POLICY
    Splitter._mpp_internal_validation_fraction = UNIMOL_INTERNAL_VALIDATION_FRACTION
    logger.info(
        "UniMolWrapper: patched kfold=1 to use a deterministic %.0f%% "
        "train-only validation holdout",
        100.0 * UNIMOL_INTERNAL_VALIDATION_FRACTION,
    )


def _masked_focal_loss_with_logits(
    y_pred,
    y_true,
    alpha: float = 0.25,
    gamma: float = 2.0,
):
    """Focal loss for sparse multilabel targets with an explicit validity mask.

    unimol_tools casts multilabel classification targets to int32.
    Consequently, missing values cannot remain NaN in its DataHub and this
    wrapper serializes them as UNIMOL_NAN_SENTINEL == -1. The upstream
    focal loss only masks NaN, so it interprets -1 as a real target and
    constructs the malformed two-class target [2, -1]. On sparse datasets
    such as MUV that drives every endpoint probability toward zero.

    Only exact binary targets are allowed to contribute to the loss. Returning
    y_pred.sum() * 0 for an all-missing batch preserves a valid autograd graph
    without introducing a gradient.
    """
    import torch

    if y_pred.numel() != y_true.numel():
        raise ValueError(
            "masked multilabel focal loss requires prediction/target sizes "
            f"to match, got {tuple(y_pred.shape)} vs {tuple(y_true.shape)}"
        )

    logits = y_pred.reshape(-1)
    targets = y_true.reshape(-1).to(dtype=logits.dtype)
    valid = torch.isfinite(targets) & ((targets == 0) | (targets == 1))
    if not torch.any(valid):
        return logits.sum() * 0.0

    logits = logits[valid]
    targets = targets[valid]
    probs = torch.sigmoid(logits)
    p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
    p_t = p_t.clamp(min=1e-5, max=1.0)
    return (
        -float(alpha)
        * torch.pow(1.0 - p_t, float(gamma))
        * torch.log(p_t)
    ).mean()


def _force_masked_multilabel_focal_once() -> None:
    """Register the sentinel-aware focal loss in unimol_tools.

    The patch is project-local and idempotent; it does not edit site-packages.
    It affects only multilabel_classification with loss_key='focal'.
    """
    try:
        from unimol_tools.models import nnmodel as _nnmodel
    except ImportError:
        return

    registry = _nnmodel.LOSS_RREGISTER["multilabel_classification"]
    if registry.get("_mpp_missing_target_mask_v1", False):
        return
    registry["focal"] = _masked_focal_loss_with_logits
    registry["_mpp_missing_target_mask_v1"] = True
    logger.info(
        "UniMolWrapper: registered sentinel-aware masked focal loss for "
        "multilabel classification (valid targets are exactly {0,1})"
    )



def _force_single_process_conformer_once() -> None:
    """Patch unimol_tools.data.conformer to (1) disable multiprocessing.Pool
    (which deadlocks on SIDER multi-task predict) and (2) add a per-molecule
    timeout to RDKit ETKDG (which can spin forever on certain SIDER mols).

    Two failure modes observed:

    1. ``multiprocessing.Pool`` deadlock during test-stage conformer gen
       on SIDER (27-task multilabel) — `pool.imap` never returns even
       though all workers finish. Single-process avoids this.

    2. After (1) is fixed, RDKit's ``AllChem.EmbedMolecule`` spins on at
       least one SIDER train molecule (we observed the progress bar stuck
       at 2/1141 for 55 min). We wrap ``inner_smi2coords`` in a SIGALRM
       timeout that, on miss, falls back to 2D coords + zero-3D — the
       same fallback unimol_tools already does internally for unembeddable
       molecules.

    Idempotent — safe to call from every UniMolWrapper.__init__.
    """
    try:
        from unimol_tools.data import conformer as _cf
    except ImportError:
        return

    # Part 1: force single-process Pool
    for cls_name in ("ConformerGen", "UniMolV2Feature"):
        cls = getattr(_cf, cls_name, None)
        if cls is None or getattr(cls, "_mpp_single_process_patched", False):
            continue
        _orig = cls._init_features
        def _patched(self, _orig=_orig, **params):
            params["multi_process"] = False
            return _orig(self, **params)
        cls._init_features = _patched
        cls._mpp_single_process_patched = True
        logger.info(
            "UniMolWrapper: patched %s._init_features to single-process "
            "ETKDG (workaround for SIDER multilabel hang)", cls_name,
        )

    # Part 2: add ETKDG timeout via subprocess isolation. The previous
    # SIGALRM approach couldn't interrupt RDKit's C++ EmbedMolecule —
    # SIGALRM is only delivered between Python bytecode and pure-C extensions
    # like RDKit's ETKDG hold the GIL through the whole call. Running each
    # ETKDG inside a forked subprocess lets us kill the child on timeout.
    if getattr(_cf, "_mpp_etkdg_timeout_patched", False):
        return
    import multiprocessing as _mp
    from rdkit import Chem
    from rdkit.Chem import AllChem

    _orig_smi2coords = _cf.inner_smi2coords

    def _etkdg_worker(smi, seed, mode, remove_hs, return_mol, q):
        try:
            res = _orig_smi2coords(smi, seed=seed, mode=mode,
                                   remove_hs=remove_hs, return_mol=return_mol)
            q.put(("ok", res))
        except Exception as e:
            q.put(("err", str(e)))

    def _patched_inner_smi2coords(smi, seed=42, mode='fast', remove_hs=True,
                                  return_mol=False):
        # Run ETKDG inside a forked child; main process waits up to 30s.
        # If child hangs, we terminate it and fall back to 2D coords.
        # Use 'fork' explicitly so the patched _orig_smi2coords closure is
        # inherited; on Linux this is the default anyway.
        ctx = _mp.get_context("fork")
        q = ctx.Queue()
        p = ctx.Process(target=_etkdg_worker,
                        args=(smi, seed, mode, remove_hs, return_mol, q))
        p.start()
        p.join(30)  # 30 s timeout
        if p.is_alive():
            p.terminate()
            p.join(1)
            if p.is_alive():
                p.kill()
            logger.warning("ETKDG timeout (30s) on SMILES %r — fallback to 2D", smi)
            return _fallback_2d_coords(smi, remove_hs, return_mol)
        # Drain queue
        try:
            status, payload = q.get_nowait()
        except Exception:
            return _fallback_2d_coords(smi, remove_hs, return_mol)
        if status == "ok":
            return payload
        logger.warning("ETKDG child error on SMILES %r: %s — fallback to 2D", smi, payload)
        return _fallback_2d_coords(smi, remove_hs, return_mol)

    def _fallback_2d_coords(smi, remove_hs, return_mol):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES cannot be processed by Uni-Mol: {smi!r}")
        mol = AllChem.AddHs(mol)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        try:
            AllChem.Compute2DCoords(mol)
            coordinates = mol.GetConformer().GetPositions().astype(np.float32)
        except Exception:
            coordinates = np.zeros((len(atoms), 3), dtype=np.float32)
        if return_mol:
            return mol
        if remove_hs:
            idx = [i for i, a in enumerate(atoms) if a != 'H']
            return [atoms[i] for i in idx], coordinates[idx], mol
        return atoms, coordinates, mol

    _cf.inner_smi2coords = _patched_inner_smi2coords
    _cf._mpp_etkdg_timeout_patched = True
    logger.info(
        "UniMolWrapper: patched inner_smi2coords with subprocess-isolated "
        "30s timeout (replaces previous SIGALRM that couldn't interrupt RDKit C++)"
    )


def _force_smiles_conformer_cache_once() -> None:
    """Monkey-patch ``ConformerGen.single_process`` (Uni-Mol's per-molecule
    conformer generator) to consult a SMILES-keyed disk cache BEFORE running
    RDKit ETKDG. Saves 30-60 min/fold when the same molecules recur across
    folds or across re-runs.

    Why SMILES-keyed (not file-keyed like conf_cache_level=1's train.sdf):
      5-fold OOF feeds different 80%-train subsets per fold. Uni-Mol's
      ``conf_cache_level=1`` writes train.sdf on the first call but never
      refreshes it, so calling fit() with a different subset while SDF
      exists causes SMILES ↔ target misalignment (silent wrong-target
      training). SMILES-keyed cache avoids this entirely — each molecule is
      independently looked up.

    Cache layout::

        <cache_dir>/{sha1(smiles).hex}.npz    # np.savez(atoms, coords)

    ``cache_dir`` defaults to ``./.unimol_smiles_cache`` (cwd-relative) but
    is overridable via the ``UNIMOL_SMILES_CACHE_DIR`` env var. One cache
    file is ~100-500 bytes (depends on atom count); 10k molecules ≈ 5MB.

    Idempotent — safe to call from every UniMolWrapper.__init__.
    """
    try:
        from unimol_tools.data import conformer as _cf
    except ImportError:
        return

    if getattr(_cf.ConformerGen, "_mpp_smiles_cache_patched", False):
        return

    import hashlib
    import os
    from pathlib import Path

    cache_dir = Path(os.environ.get(
        "UNIMOL_SMILES_CACHE_DIR", ".unimol_smiles_cache"
    ))
    cache_dir.mkdir(parents=True, exist_ok=True)

    _orig_single = _cf.ConformerGen.single_process
    _orig_inner = _cf.inner_smi2coords

    def _cache_key(smiles: str) -> Path:
        h = hashlib.sha1(smiles.encode("utf-8")).hexdigest()
        return cache_dir / f"{h}.npz"

    def _load_cached(smiles: str):
        """Return (atoms, coords, mol) tuple from disk cache or None."""
        path = _cache_key(smiles)
        if not path.exists():
            return None
        try:
            data = np.load(path, allow_pickle=True)
            atoms = data["atoms"].tolist()
            coords = data["coords"].astype(np.float32)
            # We can't pickle a mol with a conformer through npz — create a
            # minimal mol via the SMILES so the caller has something to use.
            # Uni-Mol only needs mol.GetConformer() downstream; the mol
            # object itself is only used in save_mol2sdf which we no longer
            # need (since we run ETKDG only for new SMILES which DO get
            # saved by Uni-Mol automatically).
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            return atoms, coords, mol
        except Exception:
            return None

    def _save_cached(smiles: str, atoms, coords) -> None:
        """Persist (atoms, coords) to disk cache. Atomic write."""
        try:
            path = _cache_key(smiles)
            # Write to a .tmp sibling first, then atomically rename.
            tmp = path.with_name(path.name + ".tmp")
            np.savez(
                tmp,
                atoms=np.array(atoms, dtype=object),
                coords=np.asarray(coords, dtype=np.float32),
            )
            # np.savez auto-appends .npz → tmp file is "<name>.tmp.npz"
            actual_tmp = path.with_name(path.name + ".tmp.npz")
            if actual_tmp.exists():
                os.replace(str(actual_tmp), str(path))
        except Exception:
            pass  # cache write failures are non-fatal

    def _patched_single_process(self, smiles):
        """Wrap ConformerGen.single_process: try cache first, else compute
        + write to cache. Returns ``(feat, mol)`` to match original signature
        (unimol_tools.data.conformer.ConformerGen.transform unpacks the tuple)."""
        cached = _load_cached(smiles)
        if cached is not None:
            atoms, coordinates, mol = cached
            # Reproduce coords2unimol(...) the original would do.
            feat = _cf.coords2unimol(
                atoms,
                coordinates,
                self.dictionary,
                self.max_atoms,
                remove_hs=self.remove_hs,
            )
            return feat, mol
        # Cache miss: delegate to original (runs ETKDG) and persist.
        result = _orig_single(self, smiles)
        # Original returns (feat, mol); persist atoms + coords for next time.
        try:
            atoms, coords, _ = _orig_inner(
                smiles, seed=self.seed, mode=self.mode,
                remove_hs=self.remove_hs,
            )
            if coords is not None and coords.shape[0] > 0 and not (coords == 0).all():
                _save_cached(smiles, atoms, coords)
        except Exception:
            pass
        return result

    _cf.ConformerGen.single_process = _patched_single_process
    _cf.ConformerGen._mpp_smiles_cache_patched = True
    logger.info(
        "UniMolWrapper: patched ConformerGen.single_process with SMILES-keyed "
        "disk cache at %s (saves ~30-60min/fold on cache hits)", cache_dir,
    )


def _force_single_label_safe_metrics_once() -> None:
    """Monkey-patch unimol_tools' ``cal_nan_metric`` and ``cal_classification_metric``
    so multi-label tasks with degenerate (single-class) validation splits do not
    crash with ``ValueError: y_true contains only one label``.

    Background: MUV has 17 imbalanced binary tasks. Per-fold val splits can end
    up with all-zeros (or all-ones) for some task, which makes
    ``sklearn.metrics.log_loss`` raise. We replace the offending metric with
    a NaN-safe variant that returns ``log_loss(y_pred, eps-clipped)`` when only
    one class is present in y_true, and skip the metric entirely if the
    prediction vector is degenerate.

    Idempotent — only runs the first time ``UniMolWrapper`` is instantiated.
    """
    try:
        from unimol_tools.utils import metrics as _mt
    except Exception:
        return

    if getattr(_mt, "_mpp_single_label_safe_patched", False):
        return

    import numpy as _np
    from sklearn.metrics import log_loss as _sk_log_loss

    _orig_cal_nan = _mt.cal_nan_metric

    def _safe_cal_nan_metric(y_true, y_pred, nan_value, metric):
        """Skip metric if a task column has only one unique label."""
        if not _np.issubdtype(y_true.dtype, _np.floating):
            y_true = y_true.astype(_np.float64)

        mask = ~_np.isnan(y_true)
        if nan_value is not None:
            mask = mask & (y_true != nan_value)

        sz = y_true.shape[1]
        results = []
        for i in range(sz):
            _mask = mask[:, i]
            if (~_mask).all():
                continue
            y_t_col = y_true[:, i][_mask]
            y_p_col = y_pred[:, i][_mask]
            unique_labels = _np.unique(y_t_col)
            if len(unique_labels) < 2:
                # Single-class column: skip (NaN-safe mean ignores it).
                continue
            try:
                results.append(metric(y_t_col, y_p_col))
            except ValueError:
                # E.g. log_loss with single class — skip safely.
                continue
        if not results:
            return _np.nan
        return float(_np.mean(results))

    _mt.cal_nan_metric = _safe_cal_nan_metric

    # Also patch log_loss_with_label to default-accept labels when missing.
    def _safe_log_loss_with_label(y_true, y_pred, labels=None):
        unique = _np.unique(y_true)
        if labels is None and len(unique) >= 2:
            labels = list(unique)
        eps = 1e-15
        y_p = _np.clip(y_pred, eps, 1.0 - eps)
        if labels is None:
            return float("nan")
        return _sk_log_loss(y_true, y_p, labels=labels)

    _mt.log_loss_with_label = _safe_log_loss_with_label

    # Patch Metrics.calculate_single_classification_threshold — unpatched, it
    # calls sklearn metrics (f1_score / average_precision_score) on the raw
    # target column WITHOUT filtering nan_value=-1, so a MUV task whose val
    # split is all-zero (or NaN-filled-to--1) crashes with
    #   "pos_label=1 is not a valid label. It should be one of [-1, 0]"
    # (average_precision_score) or single-class f1_score. We mask out the -1
    # sentinel and short-circuit to a 0.5 threshold when fewer than 2 classes
    # remain. Idempotent guard separate from the metric patch above.
    _Metrics = getattr(_mt, "Metrics", None)
    if _Metrics is not None and not getattr(
        _Metrics, "_mpp_threshold_safe_patched", False
    ):
        _orig_single_th = _Metrics.calculate_single_classification_threshold

        def _safe_single_classification_threshold(
            self, target, pred, metrics_key=None, step=20,
        ):
            # target / pred are (N, 1) for one column (see caller).
            y = _np.asarray(target).reshape(-1).astype(_np.float64)
            p = _np.asarray(pred).reshape(-1).astype(_np.float64)
            mask = ~_np.isnan(y) & (y != -1.0)
            if mask.sum() == 0:
                return 0.5
            y_clean = y[mask]
            if _np.unique(y_clean).size < 2:
                # Single-class column — any threshold metric is undefined.
                return 0.5
            # Try the original path on the cleaned column; fall back to 0.5
            # if the metric still refuses (defensive — some sklearn metrics
            # also reject degenerate predictions).
            try:
                return _orig_single_th(
                    self, y_clean.reshape(-1, 1), p[mask].reshape(-1, 1),
                    metrics_key=metrics_key, step=step,
                )
            except ValueError:
                return 0.5

        _Metrics.calculate_single_classification_threshold = (
            _safe_single_classification_threshold
        )
        _Metrics._mpp_threshold_safe_patched = True

    _mt._mpp_single_label_safe_patched = True
    logger.info(
        "UniMolWrapper: patched cal_nan_metric + log_loss_with_label "
        "+ Metrics.calculate_single_classification_threshold "
        "to skip single-label columns (workaround for MUV-like imbalanced multi-label)"
    )


@MODELS.register("UniMolWrapper")
class UniMolWrapper(BaseModel):
    """Uni-Mol 3D Transformer wrapped as a ``BaseModel``.

    The first time a given (model_size, remove_hs) combination is used,
    ``unimol_tools`` loads or downloads the pretrained checkpoint.
    """

    SUPPORTED_MODEL_SIZES = {"84m", "164m", "310m", "570m", "1.1B"}

    def __init__(
        self,
        task_type: str = "regression",
        model_size: str = "84m",
        model_name: str = "unimolv1",
        epochs: int = 40,
        lr: float = 1e-4,
        batch_size: int = 16,
        early_stopping: int = 5,
        remove_hs: bool = False,
        save_path: Optional[str] = None,
        use_cuda: bool = True,
        use_amp: bool = True,
        seed: int = 42,
        reuse_cached_fit: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if task_type not in ("regression", "classification"):
            raise ValueError(
                f"UniMolWrapper task_type must be 'regression' or 'classification', got {task_type!r}"
            )
        if model_size not in self.SUPPORTED_MODEL_SIZES:
            logger.warning(
                "model_size=%r is not in known set %s; passing through to unimol_tools.",
                model_size, sorted(self.SUPPORTED_MODEL_SIZES),
            )

        self.task_type = task_type
        self.model_size = model_size
        self.model_name = model_name
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.early_stopping = int(early_stopping)
        self.remove_hs = bool(remove_hs)
        self.use_cuda = bool(use_cuda)
        self.use_amp = bool(use_amp)
        self.seed = int(seed)
        self.reuse_cached_fit = bool(reuse_cached_fit)

        # Upstream kfold=1 uses the full optimization set as validation due to
        # empty-tuple NumPy indexing. Install a deterministic train-only 90/10
        # split before MolTrain constructs its Splitter.
        _force_single_fold_internal_validation_once()

        # Apply the global single-process conformer patch (idempotent — only
        # runs the first instantiation, even though every UniMolWrapper calls
        # it). Without this, SIDER multi-task predict hangs in Pool.imap.
        _force_single_process_conformer_once()

        # Apply the SMILES-keyed disk cache for ETKDG (idempotent). Each
        # molecule is cached as .npz keyed by sha1(smiles); repeat hits
        # skip ETKDG entirely (~50ms lookup vs ~7s/mol).
        _force_smiles_conformer_cache_once()

        # Apply the single-label-safe metric patch so multi-label tasks with
        # degenerate (all-one-class) per-fold val splits don't crash log_loss.
        _force_single_label_safe_metrics_once()
        # Uni-Mol's DataHub casts multilabel targets to int32, so missing labels
        # are represented by -1 rather than NaN. Patch the focal-loss registry
        # to exclude every non-binary target before reduction.
        _force_masked_multilabel_focal_once()



        # save_path: unimol_tools writes checkpoints + threshold + conformer
        # SDF cache here. Default is a per-instance temp dir so concurrent
        # yamls don't collide. Set explicitly in yaml to enable cross-run
        # reuse (skip fit if model_0.pth + threshold.dat already present).
        self.save_path = save_path or tempfile.mkdtemp(prefix="unimol_run_")
        os.makedirs(self.save_path, exist_ok=True)

        # populated by .fit()
        self._target_cols: List[str] = []
        self._is_multitask: bool = False
        self._trainer = None       # unimol_tools.MolTrain instance
        self._predictor = None     # unimol_tools.MolPredict instance

        # Predict cache: MLTrainer calls predict() AND predict_proba() on each
        # of train/valid/test, and then again when writing molecule_predictions.csv —
        # ~6–10 redundant calls per fit. Each call triggers fresh RDKit ETKDG
        # conformer generation + a full GPU forward pass (~30s–2min for 2K
        # molecules). Cache the raw probability outputs by record identity so
        # subsequent calls return instantly.
        self._predict_cache: dict = {}    # key: id(dataset) → np.ndarray

    # ------------------------------------------------------------------ #
    # records ↔ DataFrame conversion
    # ------------------------------------------------------------------ #

    # unimol_tools's metric helpers default nan_value=-1.0 (see
    # unimol_tools/utils/metrics.py cal_classification_metric). Multi-task
    # CSVs must use this exact sentinel for missing labels — otherwise
    # blank cells become a third class and _calculate_metrics crashes with
    # "y_true contains 3 classes". -1.0 is safe for binary cls (labels {0,1})
    # and regression (we don't expect exact -1.0 collisions for MoleculeNet).
    UNIMOL_NAN_SENTINEL = -1.0

    def _records_to_df(self, records: Iterable[DataRecord],
                       has_target: bool = True) -> pd.DataFrame:
        rows = []
        for i, r in enumerate(records):
            row = {"SMILES": r.smiles, "mol_id": r.mol_id or str(i)}
            if has_target:
                t = r.target
                if isinstance(t, np.ndarray):
                    for k, v in enumerate(t):
                        v = float(v)
                        row[f"target_{k}"] = (self.UNIMOL_NAN_SENTINEL
                                              if np.isnan(v) else v)
                elif t is None:
                    row["target"] = self.UNIMOL_NAN_SENTINEL
                else:
                    v = float(t)
                    row["target"] = (self.UNIMOL_NAN_SENTINEL
                                     if np.isnan(v) else v)
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # BaseModel: fit / predict / predict_proba / save / load
    # ------------------------------------------------------------------ #

    def fit(self, train_data: List[DataRecord], valid_data=None) -> None:
        """Train Uni-Mol on the supplied outer-training partition.

        ``valid_data`` is deliberately ignored: the project-local one-fold
        splitter creates a seeded 90/10 holdout solely inside ``train_data``
        for early stopping/checkpoint selection. Thus an outer OOF fold never
        sees its held-out rows, and a final fit never sees OGB valid/test rows.

        If ``reuse_cached_fit`` is True (default) and the configured
        ``save_path`` already holds a trained ``model_0.pth``, fit is
        skipped — the existing checkpoint is reused. Useful when you've
        moved a finished run's tmp dir to a stable location, or when the
        same yaml is re-run while iterating downstream analysis.
        """
        if not train_data:
            raise ValueError("UniMolWrapper.fit: empty train_data")

        if self.reuse_cached_fit:
            ckpt = os.path.join(self.save_path, "model_0.pth")
            if os.path.isfile(ckpt) and os.path.getsize(ckpt) > 1_000_000:
                logger.info(
                    "UniMolWrapper.fit: reusing cached checkpoint at %s "
                    "(skip fit; set reuse_cached_fit=False to retrain).",
                    ckpt,
                )
                # Reconstruct minimal state needed by .predict / .predict_proba.
                df = self._records_to_df(train_data, has_target=True)
                if "target" in df.columns:
                    self._target_cols = ["target"]
                    self._is_multitask = False
                else:
                    self._target_cols = [c for c in df.columns if c.startswith("target_")]
                    self._is_multitask = len(self._target_cols) > 1
                return

        df = self._records_to_df(train_data, has_target=True)

        # Detect target columns + multi-task vs single-task
        if "target" in df.columns:
            self._target_cols = ["target"]
            self._is_multitask = False
        else:
            self._target_cols = [c for c in df.columns if c.startswith("target_")]
            self._is_multitask = len(self._target_cols) > 1
            if not self._target_cols:
                raise ValueError("UniMolWrapper.fit: no target columns detected in records")
        if self.task_type == "classification" and self._is_multitask:
            target_matrix = df[self._target_cols].to_numpy(dtype=np.float64)
            allowed = (
                (target_matrix == 0.0)
                | (target_matrix == 1.0)
                | (target_matrix == self.UNIMOL_NAN_SENTINEL)
            )
            if not np.all(allowed):
                bad = np.unique(target_matrix[~allowed])
                raise ValueError(
                    "UniMolWrapper.fit: multilabel classification targets "
                    f"must be 0, 1, or {self.UNIMOL_NAN_SENTINEL}; "
                    f"got {bad[:10]}"
                )
            valid = (target_matrix == 0.0) | (target_matrix == 1.0)
            valid_per_task = valid.sum(axis=0)
            if np.any(valid_per_task == 0):
                missing_tasks = np.flatnonzero(valid_per_task == 0).tolist()
                raise ValueError(
                    "UniMolWrapper.fit: no labeled training examples for "
                    f"multilabel task indices {missing_tasks}"
                )
            pos_per_task = (target_matrix == 1.0).sum(axis=0)
            neg_per_task = (target_matrix == 0.0).sum(axis=0)
            single_class = np.flatnonzero(
                (pos_per_task == 0) | (neg_per_task == 0)
            ).tolist()
            if single_class:
                logger.warning(
                    "UniMolWrapper.fit: single-class training task indices %s; "
                    "their missing labels remain masked",
                    single_class,
                )
            logger.info(
                "UniMolWrapper.fit: sparse multilabel targets valid=%d "
                "missing=%d (%.2f%% missing), positives=%d; "
                "loss_policy=mask_nonbinary_targets_v1",
                int(valid.sum()),
                int((~valid).sum()),
                100.0 * float((~valid).mean()),
                int((target_matrix == 1.0).sum()),
            )



        # Map task_type → unimol_tools.task argument
        # Bug fix: unimol_tools hardcodes OUTPUT_DIM["regression"] = 1, so for
        # multi-target regression we must use "multilabel_regression" to get
        # the model's classification_head.out_proj sized to num_targets.
        # Without this fix, multi-task ClinTox (T=2) etc. crash with
        # "could not broadcast input array from shape (n,1) into shape (n*T,1)"
        # at end of fold 1 when y_pred[te_idx] = _y_pred fails.
        if self.task_type == "classification":
            ut_task = "multilabel_classification" if self._is_multitask else "classification"
        else:
            ut_task = "multilabel_regression" if self._is_multitask else "regression"

        logger.info(
            "UniMolWrapper.fit: n_train=%d, target_cols=%s, ut_task=%s, save_path=%s",
            len(train_data), self._target_cols, ut_task, self.save_path,
        )

        # unimol_tools.MolTrain.fit accepts a CSV path, a dict (with custom
        # 3D coords), or a SMILES list — NOT a pandas DataFrame. Dump to
        # an intermediate CSV in our save_path.
        train_csv = os.path.join(self.save_path, "train.csv")
        df.to_csv(train_csv, index=False)

        # Conformer cache: see note about why we DON'T use a bare train.sdf
        # — 5-fold OOF feeds different subsets per fold, and Uni-Mol's
        # conf_cache_level=1 won't refresh the SDF when input molecules
        # change, leading to target/SMILES misalignment. Instead, see
        # ``_force_smiles_conformer_cache_once`` (applied in __init__): it
        # monkey-patches ConformerGen.single_process to look up a
        # SMILES-keyed npz cache in evidence/{dataset}/.smiles_cache/, so
        # even when input subset changes fold-to-fold, any SMILES the cache
        # already contains is reused (skip ETKDG) and any new SMILES still
        # runs ETKDG (then gets added).
        train_data_arg = train_csv

        # Build MolTrain. Many of these params expose Uni-Mol internals;
        # the defaults match the values used in the Uni-Mol paper's
        # MoleculeNet finetune (epochs=40, lr=1e-4, bs=16).
        #
        # Pass the configured seed explicitly because Uni-Mol Tools otherwise
        # falls back to its own default seed.
        logger.info("UniMolWrapper.fit: passing seed=%d into MolTrain (will reseed torch/numpy/random)", self.seed)
        from unimol_tools import MolTrain

        self._trainer = MolTrain(
            task=ut_task,
            data_type="molecule",
            epochs=self.epochs,
            learning_rate=self.lr,
            batch_size=self.batch_size,
            early_stopping=self.early_stopping,
            metrics="none",
            split="random",         # project-patched seeded train-only holdout
            kfold=1,                # one model; patched to a real 90/10 split
            save_path=self.save_path,
            remove_hs=self.remove_hs,
            smiles_col="SMILES",
            target_cols=self._target_cols,
            target_anomaly_check=False,
            smiles_check="filter",
            target_normalize="auto",
            use_cuda=self.use_cuda,
            use_amp=self.use_amp,
            use_ddp=False,
            use_gpu="all",
            model_name=self.model_name,
            model_size=self.model_size,
            conf_cache_level=1,
        )

        # Uni-Mol Tools reads these values from its trainer configuration after
        # initialization, so set them before fitting.
        try:
            self._trainer.config.seed = int(self.seed)
            self._trainer.config.split_seed = int(self.seed)
            logger.info("UniMolWrapper.fit: patched MolTrain.config.seed = %d", self.seed)
        except Exception as exc:
            logger.warning("UniMolWrapper.fit: failed to patch MolTrain seed: %s", exc)
        self._trainer.fit(data=train_csv)

    def predict(self, dataset: List[DataRecord]) -> np.ndarray:
        """Return hard predictions: thresholded labels for cls, raw values for reg.

        Output shape: ``(N,)`` single-task, ``(N, K)`` multi-task.
        """
        return self._maybe_threshold(self._raw_predict(dataset))

    def _raw_predict(self, dataset: List[DataRecord]) -> np.ndarray:
        """Run MolPredict + cache by dataset identity.

        MLTrainer issues ~6-10 redundant predict/predict_proba calls per fit
        (train/valid/test × predict + predict_proba + predictions.csv). Each
        bare unimol_tools.predict regenerates conformers + does a fresh GPU
        forward — ~30s for 642 mols, ~3min for 2K mols. Caching by id(dataset)
        + length/SMILES fingerprint collapses these to one forward per split.
        """
        if not dataset:
            return np.empty((0,))

        key = (id(dataset), len(dataset),
               dataset[0].smiles if dataset else "",
               dataset[-1].smiles if dataset else "")
        if key in self._predict_cache:
            return self._predict_cache[key]

        df = self._records_to_df(dataset, has_target=False)

        from unimol_tools import MolPredict
        if self._predictor is None:
            self._predictor = MolPredict(load_model=self.save_path)

        predict_csv = os.path.join(self.save_path, "predict_in.csv")
        df.to_csv(predict_csv, index=False)
        # Conformer cache: see fit() note — we don't use a bare predict SDF
        # because per-fold query subsets differ. The SMILES-keyed npz cache
        # in evidence/{dataset}/.smiles_cache/ is the safe shared cache.
        predict_data_arg = predict_csv
        preds = self._predictor.predict(data=predict_data_arg)
        preds = np.asarray(preds, dtype=float)
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds.ravel()

        self._predict_cache[key] = preds
        return preds

    def _maybe_threshold(self, preds: np.ndarray) -> np.ndarray:
        """Threshold cls probabilities at 0.5; leave reg values untouched."""
        if self.task_type == "classification":
            return (preds >= 0.5).astype(np.int64)
        return preds

    def predict_proba(self, dataset: List[DataRecord]) -> np.ndarray:
        """For cls: positive-class probabilities. For reg: raw predictions
        (kept for trainer compatibility)."""
        return self._raw_predict(dataset)

    # ------------------------------------------------------------------ #
    # save / load — unimol_tools persists everything inside save_path
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Copy unimol_tools' save_path (which already contains weights + config)
        to the user-requested artifact location."""
        target_dir = path
        if path.endswith(".pkl"):
            target_dir = path[:-len(".pkl")] + "_unimol"
        os.makedirs(os.path.dirname(target_dir) or ".", exist_ok=True)
        if os.path.abspath(target_dir) == os.path.abspath(self.save_path):
            return
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir)
        shutil.copytree(self.save_path, target_dir)
        logger.info("UniMolWrapper.save: copied training artifacts → %s", target_dir)

    def load(self, path: str) -> None:
        if path.endswith(".pkl"):
            path = path[:-len(".pkl")] + "_unimol"
        if not os.path.isdir(path):
            raise FileNotFoundError(f"UniMolWrapper.load: not a directory: {path}")
        self.save_path = path
        # Lazily re-create predictor on next predict() call
        self._predictor = None
