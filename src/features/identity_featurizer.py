"""Identity (no-op) featurizer.

Useful when a downstream model handles featurization itself, e.g. Uni-Mol
(via ``unimol_tools.MolTrain``) does its own RDKit ETKDG conformer
generation and atom-pair encoding internally. We still need a featurizer
in the yaml pipeline because the framework's main loop expects
``record.features`` to be non-None before the model is built — this
featurizer just sets ``features = smiles`` so the assertion passes.
"""

from __future__ import annotations

from typing import List

from src.core.registry import FEATURIZERS
from src.data.structures import DataRecord
from src.features.base import BaseFeaturizer


@FEATURIZERS.register("Identity")
class IdentityFeaturizer(BaseFeaturizer):
    """Pass-through featurizer: stamps ``record.features = record.smiles``."""

    def __init__(self, **kwargs):
        # Force serial; there's nothing to parallelise.
        kwargs.setdefault("disable_parallel", True)
        super().__init__(**kwargs)

    def _featurize_one(self, smiles: str) -> str:
        return smiles

    def __call__(self, records: List[DataRecord]) -> List[DataRecord]:
        for r in records:
            r.features = r.smiles
        return records
