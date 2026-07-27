"""Offline-compatible ChemBERTa regressor for SMILES strings."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.core.registry import MODELS


class RobertaRegressionHead(nn.Module):
    """Regression / classification head on top of transformer hidden states.

    ``out_channels`` defaults to 1 (single-task reg or binary cls). Set to K
    for K-task multi-label classification (Tox21=12, MUV=17, SIDER=27,
    ToxCast=617, ClinTox=2).
    """

    def __init__(self, config, out_channels: int = 1):
        super().__init__()
        dropout_prob = getattr(config, "hidden_dropout_prob", 0.1)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, out_channels)
        self.out_channels = out_channels

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0, :]
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.relu(x)
        x = self.dropout(x)
        return self.out_proj(x)


@MODELS.register("BenchmarkTransformer")
class Transformer(nn.Module):
    """ChemBERTa regressor that works with the project's ``DLArrayTrainer``."""

    def __init__(
        self,
        auto_tokenizer: str = "models/huggingface/seyonec/PubChem10M_SMILES_BPE_450k",
        freeze_core: bool = True,
        local_files_only: bool = True,
        use_safetensors: bool = True,
        cache_dir: str | None = None,
        trust_remote_code: bool = False,
        out_channels: int = 1,
        **kwargs,
    ):
        super().__init__()

        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "The 'transformers' library is required for BenchmarkTransformer. "
                "Install a torch-compatible transformers build in the current environment."
            ) from exc

        self.name = "BenchmarkTransformer"
        self.auto_tokenizer = auto_tokenizer
        self.local_files_only = local_files_only
        self.use_safetensors = use_safetensors

        load_kwargs = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
            "use_safetensors": use_safetensors,
        }
        if cache_dir:
            load_kwargs["cache_dir"] = cache_dir

        try:
            self.backbone = AutoModel.from_pretrained(auto_tokenizer, **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load ChemBERTa backbone from "
                f"'{auto_tokenizer}'. This project expects a local Hugging Face directory with "
                "safetensors weights when running under torch < 2.6. "
                "Ensure model.safetensors is present alongside config/tokenizer files. "
                f"Original error: {exc}"
            ) from exc

        if freeze_core:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.regression_head = RobertaRegressionHead(self.backbone.config, out_channels=out_channels)
        self.out_channels = out_channels

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(
                "BenchmarkTransformer expects token features with shape "
                "[batch, 2, seq_len] or [batch, seq_len, 2]."
            )

        if features.shape[1] == 2:
            token_tensor = features
        elif features.shape[2] == 2:
            token_tensor = features.transpose(1, 2)
        else:
            raise ValueError(
                "Token feature tensor must encode exactly two channels: input_ids and attention_mask."
            )

        input_ids = token_tensor[:, 0, :].long()
        attention_mask = token_tensor[:, 1, :].long()

        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.regression_head(outputs.last_hidden_state)

    def __repr__(self) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            "Benchmark ChemBERTa Transformer "
            f"(total_params={total_params}, trainable_params={trainable_params})"
        )
