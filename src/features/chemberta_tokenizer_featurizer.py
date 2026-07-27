"""Offline-compatible ChemBERTa tokenizer featurizer."""

from __future__ import annotations

import logging

import numpy as np

from src.core.registry import FEATURIZERS
from src.features.base import BaseFeaturizer

logger = logging.getLogger(__name__)


@FEATURIZERS.register("ChemBERTaTokenizer")
class ChemBERTaTokenizerFeaturizer(BaseFeaturizer):
    """Tokenize SMILES into ``input_ids`` and ``attention_mask`` for ChemBERTa."""

    def __init__(
        self,
        auto_tokenizer: str = "models/huggingface/seyonec/PubChem10M_SMILES_BPE_450k",
        max_smiles_len: int = 200,
        padding: str | bool = "max_length",
        truncation: bool = True,
        local_files_only: bool = True,
        cache_dir: str | None = None,
        trust_remote_code: bool = False,
        **kwargs,
    ):
        kwargs.setdefault("disable_parallel", True)
        super().__init__(**kwargs)

        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The 'transformers' library is required for ChemBERTaTokenizer featurization."
            ) from exc

        self.auto_tokenizer = auto_tokenizer
        self.max_smiles_len = max_smiles_len
        self.padding = "max_length" if padding is True else padding
        self.truncation = truncation

        load_kwargs = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        if cache_dir:
            load_kwargs["cache_dir"] = cache_dir

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(auto_tokenizer, **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load ChemBERTa tokenizer from "
                f"'{auto_tokenizer}'. Provide a local tokenizer directory or pre-populated cache. "
                f"Original error: {exc}"
            ) from exc

    def _featurize_one(self, smiles: str) -> np.ndarray | None:
        if not smiles or not isinstance(smiles, str):
            logger.warning("Invalid SMILES input: %r", smiles)
            return None

        try:
            tokens = self.tokenizer(
                smiles,
                max_length=self.max_smiles_len,
                padding=self.padding,
                truncation=self.truncation,
                return_attention_mask=True,
                return_tensors="np",
            )
        except Exception as exc:
            logger.warning("Failed to tokenize SMILES %r: %s", smiles, exc)
            return None

        input_ids = np.asarray(tokens["input_ids"], dtype=np.int64).squeeze(0)
        attention_mask = np.asarray(tokens["attention_mask"], dtype=np.int64).squeeze(0)
        return np.stack([input_ids, attention_mask], axis=0)
