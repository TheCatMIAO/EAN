"""Evidence Featurizer — load per-expert OOF/valid/test predictions and pack
them into a fixed-size feature vector consumable by ``EvidenceArbitration``.

The featurizer assumes ``collect_oof.py`` has already produced one npz per
(dataset, expert, seed) tuple under ``evidence/{dataset}/{expert}_seed{S}.npz``.
For each ``DataRecord`` it looks up the row matching ``(split_tag, mol_id)`` and
stacks ``[pred_m, uncertainty_m, reliability_m]`` across experts. Per-pair
absolute conflict ``|pred_a - pred_b|`` is appended if ``include_conflict=True``.

Output feature layout per record (single-task; T=1):

    features = [
        pred_1, unc_1, rel_1,
        pred_2, unc_2, rel_2,
        ...,
        pred_M, unc_M, rel_M,
        # optional: |pred_i - pred_j| over the M*(M-1)/2 unordered pairs
    ]
    shape = (3*M [+ M*(M-1)/2],)

Multi-task: pred/unc are shape (T,), and the layout becomes
``[pred_t, unc_t, rel_t]`` repeated for each task — i.e. the per-record array
is laid out as ``(M, 3*T + pair_count)`` and flattened to 1D. The downstream
``EvidenceArbitration`` model re-shapes back to ``(B, M, ...)``.

Yaml example::

    featurizer:
      type: EvidenceFeatures
      params:
        evidence_dir: evidence/freesolv
        experts: [chemberta, afp, unimol, pdv_rf]
        seed: 42
        include_conflict: true
"""

from __future__ import annotations

import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.core.registry import FEATURIZERS
from src.data.structures import DataRecord
from src.features.base import BaseFeaturizer

logger = logging.getLogger(__name__)


# Universal molecular descriptors used for the learnable reliability head
# Each value is normalized so the per-expert reliability MLP
# sees inputs of similar scale, avoiding the need for batch-norm.
N_MOL_FEATURES = 7


def _compute_mol_features(smiles: str) -> np.ndarray:
    """Return a 7-d normalized molecular feature vector or zeros on parse failure.

    Features used by the reliability MLP as a proxy for "molecule complexity":
        [n_atoms / 50, n_rotbonds / 10, n_aromatic_rings / 5,
         n_rings / 5, MolWt / 500, TPSA / 200, FractionCSP3]
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
    except ImportError:
        return np.zeros(N_MOL_FEATURES, dtype=np.float32)

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return np.zeros(N_MOL_FEATURES, dtype=np.float32)
    try:
        feats = np.array([
            mol.GetNumHeavyAtoms() / 50.0,
            Descriptors.NumRotatableBonds(mol) / 10.0,
            Descriptors.NumAromaticRings(mol) / 5.0,
            Descriptors.RingCount(mol) / 5.0,
            Descriptors.MolWt(mol) / 500.0,
            rdMolDescriptors.CalcTPSA(mol) / 200.0,
            Descriptors.FractionCSP3(mol),
        ], dtype=np.float32)
    except Exception:
        return np.zeros(N_MOL_FEATURES, dtype=np.float32)
    return np.clip(feats, 0.0, 5.0)  # safety clip against pathological molecules


@FEATURIZERS.register("EvidenceFeatures")
class EvidenceFeaturizer(BaseFeaturizer):
    """Pack per-expert (pred, uncertainty, reliability) into a flat feature
    vector keyed by ``(split_tag, mol_id)`` from disk-resident npz artifacts.
    """

    def __init__(
        self,
        evidence_dir: str,
        experts: List[str],
        seed: int = 42,
        include_conflict: bool = False,
        impute_missing: float = 0.0,
        reliability_from_uncertainty: bool = True,
        learnable_reliability: bool = False,
        use_reliability_module: bool = True,
        zero_mol_features: bool = False,
        zero_conflict_features: bool = False,
        zero_uncertainty_features: bool = False,
        **kwargs,
    ):
        # Loading from precomputed npz; nothing to parallelize.
        kwargs.setdefault("disable_parallel", True)
        super().__init__(**kwargs)
        if not experts:
            raise ValueError("EvidenceFeaturizer requires a non-empty 'experts' list.")
        self.evidence_dir = Path(evidence_dir)
        self.experts = list(experts)
        self.seed = seed
        self.include_conflict = include_conflict
        self.impute_missing = float(impute_missing)
        self.reliability_from_uncertainty = reliability_from_uncertainty
        # Whole-module ablation. When disabled, uncertainty, molecular
        # descriptors, and reliability values are omitted entirely; only the
        # expert predictions (plus any separately enabled disagreement block)
        # are emitted.
        self.use_reliability_module = bool(use_reliability_module)
        if not self.use_reliability_module and learnable_reliability:
            raise ValueError(
                "learnable_reliability must be false when "
                "use_reliability_module=false"
            )
        # When True: append molecular features (7-d) once per molecule and
        # OMIT the per-expert rel block. The downstream
        # EvidenceArbitration's per-expert reliability MLP reads
        # ``[unc_m, mol_features]`` and outputs r_m.
        self.learnable_reliability = bool(learnable_reliability)
        # u-only ablation: zero the 7-d molecular complexity vector so the
        # per-expert reliability MLP sees [u_m, zeros]. Tests whether the
        # complexity vector is load-bearing vs the uncertainty alone.
        self.zero_mol_features = bool(zero_mol_features)
        # Disagreement ablation: preserve the full feature shape and router
        # parameterisation while masking every pairwise conflict value to
        # zero.  This isolates conflict information from architecture size.
        self.zero_conflict_features = bool(zero_conflict_features)
        # Uncertainty ablation: preserve the full feature shape and model
        # parameterisation while masking explicit uncertainty values. The
        # expert predictions, molecular context, and disagreement features
        # remain unchanged.
        self.zero_uncertainty_features = bool(zero_uncertainty_features)

        self._tables: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        self._n_tasks: Optional[int] = None
        self._load_tables()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load_tables(self) -> None:
        """Read every expert's npz into an in-memory lookup."""
        for expert in self.experts:
            path = self.evidence_dir / f"{expert}_seed{self.seed}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing evidence file: {path}. "
                    "Run `python scripts/arbitration/collect_oof.py` first."
                )
            with np.load(path, allow_pickle=True) as data:
                split_tag = data["split_tag"].astype(str)
                mol_id = data["mol_id"].astype(str)
                pred = np.asarray(data["pred"], dtype=np.float32)
                unc = np.asarray(data["uncertainty"], dtype=np.float32)
                meta_raw = data["meta"].item() if "meta" in data.files else "{}"
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)

            if self._n_tasks is None:
                self._n_tasks = pred.shape[1] if pred.ndim == 2 else 1
            elif (pred.shape[1] if pred.ndim == 2 else 1) != self._n_tasks:
                raise ValueError(
                    f"Expert {expert} has n_tasks={pred.shape[1]} != "
                    f"existing n_tasks={self._n_tasks}"
                )

            by_split: Dict[str, Dict[str, np.ndarray]] = {}
            for tag in ("train", "valid", "test"):
                m = split_tag == tag
                by_split[tag] = {
                    "mol_id": mol_id[m],
                    "pred": pred[m],
                    "unc": unc[m],
                    "_lookup": {mid: i for i, mid in enumerate(mol_id[m].tolist())},
                }
            self._tables[expert] = {"by_split": by_split, "meta": meta}
            logger.info(
                "EvidenceFeaturizer: loaded %s (pred shape %s, n_tasks=%s)",
                path, pred.shape, self._n_tasks,
            )

    # ------------------------------------------------------------------ #
    # Featurization
    # ------------------------------------------------------------------ #
    @property
    def n_tasks(self) -> int:
        return self._n_tasks or 1

    @property
    def n_experts(self) -> int:
        return len(self.experts)

    @property
    def n_pairs(self) -> int:
        if not self.include_conflict:
            return 0
        return self.n_experts * (self.n_experts - 1) // 2

    @property
    def feature_dim(self) -> int:
        """Total length of the flat feature vector per molecule.

        Layout differs by ``learnable_reliability``:
        * False (default): ``[ [pred, unc, rel] * M, conflict_pairs ]``
          where ``rel = 1 - unc`` is precomputed.
        * True: ``[ [pred, unc] * M, mol_features (7), conflict_pairs ]``
          and the model computes ``r_m = MLP_m([unc_m, mol_features])``.
        """
        if not self.use_reliability_module:
            per_conflict = self.n_pairs * self.n_tasks
            return self.n_experts * self.n_tasks + per_conflict
        if self.learnable_reliability:
            per_expert = 2 * self.n_tasks
            per_conflict = self.n_pairs * self.n_tasks
            return self.n_experts * per_expert + N_MOL_FEATURES + per_conflict
        per_expert = 3 * self.n_tasks
        per_conflict = self.n_pairs * self.n_tasks
        return self.n_experts * per_expert + per_conflict

    def _lookup_one(self, expert: str, split: str, mol_id: str):
        table = self._tables[expert]["by_split"].get(split)
        if table is None:
            return None
        idx = table["_lookup"].get(mol_id)
        if idx is None:
            return None
        return table["pred"][idx], table["unc"][idx]

    def _featurize_one(self, smiles: str):  # noqa: D401, ARG002
        # Featurization is record-level (needs split_tag + mol_id) — we override
        # ``__call__`` directly instead. This stub satisfies BaseFeaturizer.
        raise NotImplementedError(
            "EvidenceFeaturizer features per-record; use __call__ directly."
        )

    def __call__(self, records: List[DataRecord]) -> List[DataRecord]:
        if not records:
            return records

        n_tasks = self.n_tasks
        per_expert_block = 3 * n_tasks
        out_records: List[DataRecord] = []
        n_missing = 0

        for record in records:
            split = (record.metadata or {}).get("split_tag", "unknown")
            if split not in ("train", "valid", "test"):
                n_missing += 1
                continue

            # Per-expert (pred, unc) lookups.
            pred_stack = np.full((self.n_experts, n_tasks), np.nan, dtype=np.float32)
            unc_stack = np.full((self.n_experts, n_tasks), np.nan, dtype=np.float32)

            any_missing = False
            for m, expert in enumerate(self.experts):
                hit = self._lookup_one(expert, split, str(record.mol_id))
                if hit is None:
                    any_missing = True
                    continue
                p, u = hit
                pred_stack[m] = p
                unc_stack[m] = u

            if any_missing:
                # Don't drop the record — imputation keeps the router stable —
                # but log if it gets bad.
                n_missing += 1

            # NaN → imputed pred=0, unc=1 (max uncertainty); reliability=0.
            pred_stack = np.nan_to_num(
                pred_stack, nan=self.impute_missing,
                posinf=self.impute_missing, neginf=self.impute_missing,
            )
            unc_stack = np.nan_to_num(
                unc_stack, nan=1.0, posinf=1.0, neginf=1.0,
            )
            if self.zero_uncertainty_features:
                unc_stack = np.zeros_like(unc_stack)

            if not self.use_reliability_module:
                # Entire reliability branch removed: no uncertainty values,
                # molecular descriptors, heuristic reliability, or learned
                # reliability inputs remain in the feature vector.
                blocks = [pred_stack[m] for m in range(self.n_experts)]
                features = np.concatenate(blocks, axis=0)
            elif self.learnable_reliability:
                # Per-expert block = [pred, unc] only — rel is learned.
                blocks = []
                for m in range(self.n_experts):
                    blocks.append(np.concatenate([
                        pred_stack[m], unc_stack[m],
                    ], axis=0))
                features = np.concatenate(blocks, axis=0)
                # Universal molecular features for the reliability MLP.
                if self.zero_mol_features:
                    mol_feats = np.zeros(N_MOL_FEATURES, dtype=np.float32)
                else:
                    mol_feats = _compute_mol_features(record.smiles)
                features = np.concatenate([features, mol_feats], axis=0)
            else:
                if self.reliability_from_uncertainty:
                    rel_stack = np.clip(1.0 - unc_stack, 0.0, 1.0)
                else:
                    rel_stack = np.ones_like(unc_stack)
                # Per-expert block: [pred, unc, rel] over T tasks.
                blocks = []
                for m in range(self.n_experts):
                    blocks.append(np.concatenate([
                        pred_stack[m], unc_stack[m], rel_stack[m],
                    ], axis=0))
                features = np.concatenate(blocks, axis=0)

            if self.include_conflict and self.n_experts >= 2:
                conflict_rows = []
                for i, j in combinations(range(self.n_experts), 2):
                    conflict_rows.append(np.abs(pred_stack[i] - pred_stack[j]))
                conflict_vec = np.concatenate(conflict_rows, axis=0)
                if self.zero_conflict_features:
                    conflict_vec = np.zeros_like(conflict_vec)
                features = np.concatenate([features, conflict_vec], axis=0)

            assert features.shape == (self.feature_dim,), (
                f"Feature shape mismatch: got {features.shape} vs {self.feature_dim}"
            )
            record.features = features.astype(np.float32)
            out_records.append(record)

        if n_missing:
            logger.warning(
                "EvidenceFeaturizer: %d/%d records had missing expert entries (imputed)",
                n_missing, len(records),
            )
        logger.info(
            "EvidenceFeaturizer: produced %d features per record (M=%d, T=%d, conflict=%s)",
            self.feature_dim, self.n_experts, n_tasks, self.include_conflict,
        )
        return out_records
