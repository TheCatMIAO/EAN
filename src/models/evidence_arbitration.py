"""Evidence Arbitration Network with conditional routing over expert evidence.

Reads the flat feature vector produced by ``EvidenceFeaturizer`` for each
molecule, reshapes it into per-expert tokens, and adds learned dataset context.
For multi-endpoint data, it can also add endpoint context. A router MLP then
produces expert weights ``alpha_m`` and fuses expert predictions:

* regression: ``y = sum_m alpha_m * y_m`` (value-space).
* classification: ``logit = sum_m alpha_m * logit(p_m)`` (logit-space) followed
  by ``sigmoid`` outside this module. The default project loss
  ``BCEWithLogits`` consumes the raw logit directly.

The flat input is:

    features (B, F)
        = concat over experts of [pred_t, unc_t, rel_t for t in tasks]
          (+ optional pair-wise |pred_a - pred_b| over T tasks)

where ``F = 3 * M * T + (M choose 2) * T * include_conflict``.

The module supports both single-task routing and endpoint-specific routing for
multi-task datasets.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import MODELS


def _sparsemax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Project ``scores`` onto the probability simplex with sparsity.

    Implements Martins & Astudillo (2016). For inputs with -inf entries
    (used by expert_dropout to mask experts), those positions stay at 0
    in the output because the projection routine ignores them via the
    sorted-cumsum support condition.

    Returns a tensor of the same shape as ``scores`` whose values along
    ``dim`` are non-negative and sum to 1, often with hard zeros.
    """
    # Sanitize -inf for sort/cumsum stability — we restore the mask after.
    inf_mask = scores == float("-inf")
    if inf_mask.any():
        sane = scores.masked_fill(inf_mask, -1e9)
    else:
        sane = scores

    sorted_scores, _ = sane.sort(dim=dim, descending=True)
    K = sane.size(dim)
    # rho = [1, 2, ..., K], shaped to broadcast along ``dim``.
    rho_shape = [1] * sane.dim()
    rho_shape[dim] = K
    rho = torch.arange(1, K + 1, device=sane.device, dtype=sane.dtype).view(rho_shape)

    cumsum = sorted_scores.cumsum(dim=dim)
    support = (1.0 + rho * sorted_scores) > cumsum
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    # tau = (cumsum_k - 1) / k, evaluated at the active size k.
    cumsum_at_k = cumsum.gather(dim, k - 1)
    tau = (cumsum_at_k - 1.0) / k.to(sane.dtype)
    out = (sane - tau).clamp(min=0.0)
    if inf_mask.any():
        out = out.masked_fill(inf_mask, 0.0)
    return out


@MODELS.register("EvidenceArbitration")
class EvidenceArbitration(nn.Module):
    """Conditionally route and combine expert predictions.

    Parameters
    ----------
    num_experts : int
        Number of evidence experts (M).
    n_tasks : int, default 1
        Endpoints per molecule (T).
    task_emb_dim : int, default 16
        Dimension of the learnable dataset-context embedding.
    hidden_dim : int, default 64
        Hidden width of the router MLP.
    dropout : float, default 0.1
    include_conflict : bool, default False
        Whether the input feature vector carries per-pair |pred_i - pred_j|.
    task_type : str, default "regression"
        "regression" → value-space fusion; "classification" → logit-space.
    n_datasets : int, default 1
        Number of dataset embeddings to maintain. The forward pass receives
        ``dataset_idx`` from the trainer (per-batch).
    dataset_idx : int, default 0
        Default dataset index used when the input doesn't carry one. We let
        the YAML pin this per experiment (one dataset per yaml).
    eps : float
    """

    # Must match src/features/evidence_featurizer.py:N_MOL_FEATURES
    N_MOL_FEATURES = 7

    def __init__(
        self,
        num_experts: int,
        n_tasks: int = 1,
        task_emb_dim: int = 16,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        expert_dropout: float = 0.0,
        include_conflict: bool = False,
        task_type: str = "regression",
        n_datasets: int = 1,
        dataset_idx: int = 0,
        gate_activation: str = "softmax",
        topk: Optional[int] = None,
        learnable_reliability: bool = False,
        shared_reliability: bool = False,
        reliability_hidden_dim: int = 16,
        alpha_temperature: float = 1.0,
        gate_init: str = "default",
        learned_alpha_weight: float = 1.0,
        chemical_factor_dim: int = 0,
        per_endpoint_alpha: bool = False,
        endpoint_emb_dim: int = 8,
        use_reliability_module: bool = True,
        use_task_conditioning: bool = True,
        gate_input_mode: str = "full",
        eps: float = 1e-6,
        **kwargs,  # absorb seed / random_state passed by ParameterInjector
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.n_tasks = int(n_tasks)
        self.use_reliability_module = bool(use_reliability_module)
        self.use_task_conditioning = bool(use_task_conditioning)
        self.task_emb_dim = int(task_emb_dim) if self.use_task_conditioning else 0
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        # Per-expert dropout: at training time, mask each expert's router score
        # with prob `expert_dropout` BEFORE softmax. Guarantees at least one
        # expert is kept per row so softmax never sees all -inf. Regularizes
        # the router against over-trusting any single expert.
        self.expert_dropout = float(expert_dropout)
        if not 0.0 <= self.expert_dropout < 1.0:
            raise ValueError(
                f"expert_dropout must be in [0, 1); got {expert_dropout}"
            )
        self.include_conflict = bool(include_conflict)
        self.task_type = task_type.lower()
        self.gate_input_mode = str(gate_input_mode).lower()
        if self.gate_input_mode not in ("full", "prediction_only", "static"):
            raise ValueError(
                "gate_input_mode must be full|prediction_only|static; "
                f"got {gate_input_mode!r}"
            )
        # Temperature on router scores before activation. T<1 produces more
        # concentrated weights, while T>1 produces more uniform weights.
        self.alpha_temperature = float(alpha_temperature)
        if self.alpha_temperature <= 0.0:
            raise ValueError(f"alpha_temperature must be > 0; got {alpha_temperature}")
        gate_init = gate_init.lower()
        if gate_init not in ("default", "uniform"):
            raise ValueError(f"gate_init must be default|uniform, got {gate_init!r}")
        self.gate_init = gate_init
        self.learned_alpha_weight = float(learned_alpha_weight)
        if not 0.0 <= self.learned_alpha_weight <= 1.0:
            raise ValueError(
                f"learned_alpha_weight must be in [0, 1]; got {learned_alpha_weight}"
            )
        # Sparse and top-K alternatives allow exact zero expert weights.
        gate_activation = gate_activation.lower()
        if gate_activation not in ("softmax", "sparsemax", "topk"):
            raise ValueError(
                f"gate_activation must be softmax|sparsemax|topk; got {gate_activation!r}"
            )
        self.gate_activation = gate_activation
        if gate_activation == "topk":
            if topk is None or topk < 1 or topk > self.num_experts:
                raise ValueError(
                    f"gate_activation=topk requires 1 <= topk <= {self.num_experts}; got {topk}"
                )
            self.topk = int(topk)
        else:
            self.topk = None
        if self.task_type not in ("regression", "classification"):
            raise ValueError(f"task_type must be regression|classification, got {task_type!r}")
        self.n_datasets = (
            max(1, int(n_datasets)) if self.use_task_conditioning else 0
        )
        if self.use_task_conditioning:
            self.register_buffer(
                "default_dataset_idx",
                torch.tensor(int(dataset_idx), dtype=torch.long),
            )
        else:
            # No dormant dataset identity is retained by the ablated model.
            self.default_dataset_idx = None
        self.eps = float(eps)

        # Evidence widths are structural properties of the selected modules.
        # Define them before constructing either the conditioned or the
        # shared router so every branch is independently buildable.
        reliability_channels = 3 if self.use_reliability_module else 1
        self._token_per_expert = reliability_channels * self.n_tasks
        self._n_pairs = (
            self.num_experts * (self.num_experts - 1) // 2
            if self.include_conflict
            else 0
        )
        self._conflict_per_token = self._n_pairs * self.n_tasks

        if self.use_task_conditioning:
            self.dataset_embedding = nn.Embedding(
                self.n_datasets, self.task_emb_dim
            )
            nn.init.normal_(self.dataset_embedding.weight, std=0.02)
        else:
            self.dataset_embedding = None

        # Per-endpoint conditional routing: the router produces
        # α of shape (B, M, T) instead of (B, M). Each (molecule, endpoint)
        # gets its own expert preference. Requires per-endpoint embedding.
        # Without conditioning inputs there is no endpoint-specific routing
        # path. A single shared router produces
        # one expert-weight vector shared by every endpoint.
        self.per_endpoint_alpha = (
            bool(per_endpoint_alpha) and self.use_task_conditioning
        )
        if not self.use_task_conditioning:
            self.endpoint_emb_dim = 0
            self.endpoint_embedding = None
        elif self.per_endpoint_alpha:
            self.endpoint_emb_dim = int(endpoint_emb_dim)
            self.endpoint_embedding = nn.Embedding(
                self.n_tasks, self.endpoint_emb_dim
            )
            nn.init.normal_(self.endpoint_embedding.weight, std=0.02)
        else:
            self.endpoint_emb_dim = 0
            self.endpoint_embedding = None

        # Per-expert token width: 3 channels × T tasks (pred, unc, rel),
        # plus dataset emb width. When include_conflict is true, the GLOBAL
        # pair-conflict vector is broadcast to all experts.
        # With per_endpoint_alpha: per-(expert, task) token uses 3 scalars
        # (pred_t, unc_t, rel_t) + endpoint_emb + per-task conflict slice.
        if not self.use_task_conditioning:
            # Collapse evidence across endpoints without retaining endpoint
            # identity or order. The resulting router emits one expert-weight
            # vector shared by every endpoint.
            token_dim = reliability_channels + self._n_pairs
        elif self.per_endpoint_alpha:
            # Per-(expert, task) token: prediction plus, when enabled,
            # uncertainty and reliability; followed by task conditions and
            # per-task disagreement.
            # + endpoint_emb (D_ep) + dataset_emb (D_ds) + per-task conflict (n_pairs)
            token_dim = (
                reliability_channels
                + self.endpoint_emb_dim
                + self.task_emb_dim
                + self._n_pairs
            )
        else:
            token_dim = (
                self._token_per_expert
                + self.task_emb_dim
                + self._conflict_per_token
            )

        # Static learned ensemble: one input-independent score per expert.
        # Multi-endpoint routing keeps a separate score vector per endpoint.
        static_tasks = self.n_tasks if self.per_endpoint_alpha else 1
        if self.gate_input_mode == "static":
            self.static_scores = nn.Parameter(torch.zeros(self.num_experts, static_tasks))
        else:
            self.register_parameter("static_scores", None)

        # Optional chemical-factor bottleneck: project each per-expert
        # token through a learned low-dim "chemical factor" space before
        # the router scores it. This bottleneck regularizes the router
        # against memorising spurious correlations in the per-mol token.
        self.chemical_factor_dim = int(chemical_factor_dim)
        if self.chemical_factor_dim > 0:
            self.factor_proj = nn.Sequential(
                nn.Linear(token_dim, self.chemical_factor_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_p),
            )
            gate_input_dim = self.chemical_factor_dim
        else:
            self.factor_proj = None
            gate_input_dim = token_dim

        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
        )
        if self.gate_init == "uniform":
            # Start from alpha = 1/M under softmax scoring. The router can still
            # move away from uniform immediately during training.
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

        # ---- Learnable reliability head ----------------------------------
        if not self.use_reliability_module and learnable_reliability:
            raise ValueError(
                "learnable_reliability must be false when "
                "use_reliability_module=false"
            )
        self.learnable_reliability = (
            bool(learnable_reliability) and self.use_reliability_module
        )
        # Ablation: when True, replace the M independent per-expert MLPs with
        # a single MLP shared across all experts. Tests whether the per-expert
        # specialization carries load beyond the molecular-complexity signal.
        self.shared_reliability = bool(shared_reliability)
        if self.learnable_reliability:
            # In the task-agnostic ablation, endpoint positions must not leak
            # through the reliability MLP. Use one permutation-invariant
            # uncertainty summary instead of T ordered uncertainty inputs.
            rel_unc_dim = self.n_tasks if self.use_task_conditioning else 1
            rel_input_dim = rel_unc_dim + self.N_MOL_FEATURES
            rel_hidden = int(reliability_hidden_dim)
            if self.shared_reliability:
                shared_head = nn.Sequential(
                    nn.Linear(rel_input_dim, rel_hidden),
                    nn.ReLU(),
                    nn.Linear(rel_hidden, 1),
                )
                self.reliability_heads = nn.ModuleList(
                    [shared_head for _ in range(self.num_experts)]
                )
            else:
                # One MLP per expert — each expert learns its own calibration
                # against the molecular complexity features it tends to fail on.
                self.reliability_heads = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(rel_input_dim, rel_hidden),
                        nn.ReLU(),
                        nn.Linear(rel_hidden, 1),
                    )
                    for _ in range(self.num_experts)
                ])
            self._rel_input_dim = rel_input_dim
            # Feature layout (learnable_reliability=True):
            #   [pred, unc] * M  +  mol_features (7)  +  conflict_pairs
            self._token_per_expert_in = 2 * self.n_tasks
            self.expected_input_dim = (
                self._token_per_expert_in * self.num_experts
                + self.N_MOL_FEATURES
                + self._conflict_per_token
            )
            self._last_reliability: Optional[torch.Tensor] = None
        elif self.use_reliability_module:
            self.reliability_heads = None
            self._rel_input_dim = 0
            self._token_per_expert_in = self._token_per_expert
            self.expected_input_dim = (
                self._token_per_expert_in * self.num_experts + self._conflict_per_token
            )
            self._last_reliability = None
        else:
            # Whole reliability module removed. The model receives only one
            # prediction vector per expert; uncertainty, molecular context,
            # reliability heads, reliability scores, and their router
            # connections do not exist in this variant.
            self.reliability_heads = None
            self._rel_input_dim = 0
            self._token_per_expert_in = self.n_tasks
            self.expected_input_dim = (
                self._token_per_expert_in * self.num_experts
                + self._conflict_per_token
            )
            self._last_reliability = None

        # The most recent (alpha, scores, expert_pred) — populated on every
        # forward so the trainer can compute oracle-distillation loss and dump
        # per-mol α for interpretability.
        self._last_alpha: Optional[torch.Tensor] = None
        self._last_scores: Optional[torch.Tensor] = None
        self._last_expert_pred: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def _split_features(self, features: torch.Tensor):
        """Reshape flat feature vector into per-expert blocks + optional extras.

        Returns ``(expert_block, conflict_block, mol_features)``:
        * expert_block: (B, M, token_in) — token_in=3T (heuristic rel) or 2T (learnable rel)
        * conflict_block: (B, n_pairs * T)
        * mol_features: (B, N_MOL_FEATURES) when learnable_reliability, else (B, 0)
        """
        if features.ndim != 2:
            raise ValueError(f"Expected (B, F) features, got shape {tuple(features.shape)}")
        B, F_in = features.shape
        if F_in != self.expected_input_dim:
            raise ValueError(
                f"EvidenceArbitration expects input_dim={self.expected_input_dim} "
                f"(M={self.num_experts}, T={self.n_tasks}, "
                f"learnable_rel={self.learnable_reliability}, conflict={self.include_conflict}); "
                f"got {F_in}."
            )

        expert_size = self._token_per_expert_in * self.num_experts
        expert_block = features[:, :expert_size]
        expert_block = expert_block.view(B, self.num_experts, self._token_per_expert_in)

        offset = expert_size
        if self.learnable_reliability:
            mol_features = features[:, offset:offset + self.N_MOL_FEATURES]
            offset += self.N_MOL_FEATURES
        else:
            mol_features = features.new_zeros((B, 0))

        if self.include_conflict and self._conflict_per_token > 0:
            conflict_block = features[:, offset:]
        else:
            conflict_block = features.new_zeros((B, 0))

        return expert_block, conflict_block, mol_features

    def forward(
        self,
        features: torch.Tensor,
        dataset_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return fused prediction (regression value or classification logit).

        Output shape: ``(B, n_tasks)`` — when ``n_tasks==1`` this is ``(B, 1)``,
        directly consumable by BCEWithLogits / MSE in the existing MLPTrainer.
        """
        expert_block, conflict_block, mol_features = self._split_features(features)
        B = features.shape[0]

        # ---- Per-expert reliability (learnable r_m if enabled) ---------
        if self.learnable_reliability:
            # expert_block contains [pred, unc] per expert; extract unc slice.
            unc_slice = expert_block[:, :, self.n_tasks : 2 * self.n_tasks]  # (B, M, T)
            if self.use_task_conditioning:
                rel_unc = unc_slice
            else:
                rel_unc = unc_slice.mean(dim=-1, keepdim=True)
            mol_feat_broadcast = mol_features.unsqueeze(1).expand(
                B, self.num_experts, self.N_MOL_FEATURES,
            )
            # Per-expert reliability MLP: input = [unc_m (T), mol_features (K)]
            rel_input = torch.cat([rel_unc, mol_feat_broadcast], dim=-1)
            rel_logits = []
            for m, head in enumerate(self.reliability_heads):
                rel_logits.append(head(rel_input[:, m]))  # (B, 1)
            rel_logits = torch.cat(rel_logits, dim=-1)  # (B, M)
            r_m = torch.sigmoid(rel_logits).unsqueeze(-1)  # (B, M, 1)
            # Cache for inspection scripts.
            self._last_reliability = r_m.detach().squeeze(-1)
            # Token = [pred, unc, r_learned] per expert (T tasks each).
            r_m = r_m.expand(B, self.num_experts, self.n_tasks)
            full_expert_block = torch.cat([expert_block, r_m], dim=-1)  # (B, M, 3T)
        else:
            full_expert_block = expert_block

        # ---- Per-expert token assembly ---------------------------------
        if self.dataset_embedding is None:
            ds_emb = features.new_zeros((B, 0))
        else:
            if dataset_idx is None:
                ds_idx = self.default_dataset_idx.expand(B)
            else:
                ds_idx = dataset_idx.to(features.device)
            ds_emb = self.dataset_embedding(ds_idx)  # (B, D_ds)

        if self.per_endpoint_alpha:
            # Build per-(expert, task) tokens.
            # full_expert_block: (B, M, 3T) layout = [pred(T), unc(T), rel(T)].
            T = self.n_tasks
            pred_per = full_expert_block[:, :, :T]                # (B, M, T)
            if self.use_reliability_module:
                unc_per = full_expert_block[:, :, T:2*T]          # (B, M, T)
                rel_per = full_expert_block[:, :, 2*T:3*T]        # (B, M, T)
                # Stack per-task channels: per_token (B, M, T, 3)
                if self.gate_input_mode == "prediction_only":
                    channels = torch.stack(
                        [
                            pred_per,
                            torch.zeros_like(unc_per),
                            torch.zeros_like(rel_per),
                        ],
                        dim=-1,
                    )
                else:
                    channels = torch.stack([pred_per, unc_per, rel_per], dim=-1)
            else:
                # Whole reliability branch removed: prediction is the only
                # per-expert channel reaching the router.
                channels = pred_per.unsqueeze(-1)

            chunks = [channels]
            if self.endpoint_embedding is not None:
                # Endpoint embedding: (T, D_ep) → (B, M, T, D_ep)
                ep_idx = torch.arange(T, device=features.device)
                ep_emb = self.endpoint_embedding(ep_idx)  # (T, D_ep)
                ep_emb = ep_emb.view(
                    1, 1, T, self.endpoint_emb_dim
                ).expand(B, self.num_experts, T, self.endpoint_emb_dim)
                chunks.append(ep_emb)
            if self.task_emb_dim > 0:
                # Dataset embedding: (B, D_ds) → (B, M, T, D_ds)
                ds_broad = ds_emb.view(
                    B, 1, 1, self.task_emb_dim
                ).expand(B, self.num_experts, T, self.task_emb_dim)
                chunks.append(ds_broad)

            if self.include_conflict and self._n_pairs > 0:
                if self.gate_input_mode == "full":
                    # (B, n_pairs * T) -> (B, n_pairs, T) -> (B, M, T, n_pairs)
                    cf_reshaped = conflict_block.view(B, self._n_pairs, T)
                    cf_per_task = cf_reshaped.permute(0, 2, 1)
                    cf_broad = cf_per_task.view(B, 1, T, self._n_pairs).expand(
                        B, self.num_experts, T, self._n_pairs
                    )
                else:
                    cf_broad = channels.new_zeros(
                        (B, self.num_experts, T, self._n_pairs)
                    )
                chunks.append(cf_broad)

            tokens = torch.cat(chunks, dim=-1)  # (B, M, T, token_dim)

            if self.factor_proj is not None:
                tokens = self.factor_proj(tokens)  # (B, M, T, factor_dim)

            # Gate scores per (expert, task).
            if self.gate_input_mode == "static":
                scores_full = self.static_scores.unsqueeze(0).expand(B, -1, -1)
            else:
                scores_full = self.gate(tokens).squeeze(-1)  # (B, M, T)
            # Apply expert_dropout per molecule (same mask across tasks).
            if self.training and self.expert_dropout > 0.0 and self.num_experts > 1:
                keep_prob = 1.0 - self.expert_dropout
                keep_mask = torch.bernoulli(
                    torch.full((B, self.num_experts), keep_prob, device=scores_full.device)
                )
                empty_rows = keep_mask.sum(dim=-1) == 0
                if empty_rows.any():
                    rescue = torch.argmax(
                        torch.rand(empty_rows.sum().item(), self.num_experts,
                                   device=scores_full.device),
                        dim=-1,
                    )
                    keep_mask[empty_rows] = 0
                    keep_mask[empty_rows, rescue] = 1
                keep_mask_T = keep_mask.unsqueeze(-1).expand(B, self.num_experts, T)
                scores_full = scores_full.masked_fill(keep_mask_T == 0, float("-inf"))

            self._last_scores = scores_full

            if self.alpha_temperature != 1.0:
                scores_full = scores_full / self.alpha_temperature

            if self.gate_activation == "softmax":
                alpha_full = F.softmax(scores_full, dim=1)  # softmax over M
            elif self.gate_activation == "topk":
                topk_vals, topk_idx = scores_full.topk(self.topk, dim=1)
                mask = torch.zeros_like(scores_full).scatter_(1, topk_idx, 1.0)
                masked = scores_full.masked_fill(mask == 0, float("-inf"))
                alpha_full = F.softmax(masked, dim=1)
            else:
                # sparsemax over expert dim — reshape to last dim, apply, restore.
                # _sparsemax expects last-dim normalisation; permute to put M last.
                s_perm = scores_full.permute(0, 2, 1).contiguous()  # (B, T, M)
                a_perm = _sparsemax(s_perm, dim=-1)
                alpha_full = a_perm.permute(0, 2, 1).contiguous()  # (B, M, T)

            if self.learned_alpha_weight < 1.0:
                uniform_alpha = torch.full_like(alpha_full, 1.0 / self.num_experts)
                alpha_full = (
                    self.learned_alpha_weight * alpha_full
                    + (1.0 - self.learned_alpha_weight) * uniform_alpha
                )

            self._last_alpha = alpha_full.detach()  # (B, M, T)
            # Non-detached views for trainer-side aux losses (e.g. aux α-regularizer).
            self._last_alpha_train = alpha_full
            # Save expert preds for inspection.
            self._last_expert_pred = pred_per.detach()
            self._last_expert_pred_train = pred_per

            # Fuse per-task: sum_m alpha_full * pred_per_expert  (B, T)
            if self.task_type == "regression":
                fused = (alpha_full * pred_per).sum(dim=1)  # (B, T)
            else:
                p = pred_per.clamp(self.eps, 1.0 - self.eps)
                logit = torch.log(p / (1.0 - p))
                fused = (alpha_full * logit).sum(dim=1)
            return fused

        # ---- Shared weights without conditioning inputs -----------------
        if not self.use_task_conditioning:
            T = self.n_tasks
            pred_gate = full_expert_block[:, :, :T].mean(dim=-1, keepdim=True)
            if self.use_reliability_module:
                unc_gate = full_expert_block[:, :, T:2*T].mean(
                    dim=-1, keepdim=True
                )
                rel_gate = full_expert_block[:, :, 2*T:3*T].mean(
                    dim=-1, keepdim=True
                )
                if self.gate_input_mode == "prediction_only":
                    gate_expert_block = torch.cat(
                        [
                            pred_gate,
                            torch.zeros_like(unc_gate),
                            torch.zeros_like(rel_gate),
                        ],
                        dim=-1,
                    )
                else:
                    gate_expert_block = torch.cat(
                        [pred_gate, unc_gate, rel_gate], dim=-1
                    )
            else:
                gate_expert_block = pred_gate
        elif self.gate_input_mode == "prediction_only" and self.use_reliability_module:
            gate_expert_block = torch.cat(
                [
                    full_expert_block[:, :, : self.n_tasks],
                    torch.zeros_like(full_expert_block[:, :, self.n_tasks :]),
                ],
                dim=-1,
            )
        else:
            gate_expert_block = full_expert_block
        token_chunks = [gate_expert_block]  # (B, M, 3T)

        if self.task_emb_dim > 0:
            ds_emb_broad = ds_emb.unsqueeze(1).expand(
                B, self.num_experts, self.task_emb_dim
            )
            token_chunks.append(ds_emb_broad)

        if self.include_conflict and self._conflict_per_token > 0:
            if self.gate_input_mode == "full":
                if not self.use_task_conditioning:
                    # (B, pairs * T) -> task-invariant mean per pair.
                    conflict_gate = conflict_block.view(
                        B, self._n_pairs, self.n_tasks
                    ).mean(dim=-1)
                    cf_broad = conflict_gate.unsqueeze(1).expand(
                        B, self.num_experts, self._n_pairs
                    )
                else:
                    cf_broad = conflict_block.unsqueeze(1).expand(
                        B, self.num_experts, self._conflict_per_token
                    )
            else:
                cf_broad = full_expert_block.new_zeros(
                    (B, self.num_experts, self._conflict_per_token)
                )
            token_chunks.append(cf_broad)

        tokens = torch.cat(token_chunks, dim=-1)  # (B, M, token_dim)

        # V6 chemical factor bottleneck: project each (B, M, token_dim)
        # token through a learned low-dim factor space before scoring.
        if self.factor_proj is not None:
            tokens = self.factor_proj(tokens)  # (B, M, chemical_factor_dim)

        # ---- Gate scoring -----------------------------------------------
        if self.gate_input_mode == "static":
            scores = self.static_scores[:, 0].unsqueeze(0).expand(B, -1)
        else:
            scores = self.gate(tokens).squeeze(-1)  # (B, M)

        if self.training and self.expert_dropout > 0.0 and self.num_experts > 1:
            # keep_prob per expert; sample a Bernoulli mask of shape (B, M).
            keep_prob = 1.0 - self.expert_dropout
            keep_mask = torch.bernoulli(
                torch.full((B, self.num_experts), keep_prob, device=scores.device)
            )
            # Make sure at least one expert is kept per sample — if a row is
            # all-zero, pin keep on a random expert chosen via argmax of
            # uniform noise (avoids a deterministic "always expert 0" bias).
            empty_rows = keep_mask.sum(dim=-1) == 0
            if empty_rows.any():
                rescue = torch.argmax(
                    torch.rand(empty_rows.sum().item(), self.num_experts,
                               device=scores.device),
                    dim=-1,
                )
                keep_mask[empty_rows] = 0
                keep_mask[empty_rows, rescue] = 1
            scores = scores.masked_fill(keep_mask == 0, float("-inf"))

        # Cache pre-activation scores BEFORE projection so the oracle-
        # distillation loss in EvidenceArbitrationTrainer can apply CE
        # against them. After softmax/sparsemax these no longer carry useful
        # logit signal.
        self._last_scores = scores

        # Apply temperature on the (finite part of the) scores so the
        # activation sees scaled values. -inf positions (expert_dropout
        # masks) stay at -inf since -inf / T = -inf for T > 0.
        if self.alpha_temperature != 1.0:
            scores = scores / self.alpha_temperature

        if self.gate_activation == "softmax":
            alpha = F.softmax(scores, dim=-1)
        elif self.gate_activation == "topk":
            # Hard top-K: keep the K highest scores, mask the rest, then softmax
            # within the kept set. Non-kept experts get exactly α=0.
            topk_vals, topk_idx = scores.topk(self.topk, dim=-1)
            mask = torch.zeros_like(scores).scatter_(-1, topk_idx, 1.0)
            masked = scores.masked_fill(mask == 0, float("-inf"))
            alpha = F.softmax(masked, dim=-1)
        else:  # sparsemax
            alpha = _sparsemax(scores, dim=-1)
        if self.learned_alpha_weight < 1.0:
            uniform_alpha = torch.full_like(alpha, 1.0 / self.num_experts)
            alpha = (
                self.learned_alpha_weight * alpha
                + (1.0 - self.learned_alpha_weight) * uniform_alpha
            )
        self._last_alpha = alpha.detach()
        # Non-detached view used by trainer-side aux losses (e.g. aux α-regularizer
        # in MLPTrainer). Detached copy above is for inspection / dumps.
        self._last_alpha_train = alpha

        # ---- Pull pred slice out of expert_block ------------------------
        # Per-expert block always begins with pred (T). Layout differs:
        #   * heuristic rel: [pred (T), unc (T), rel (T)]
        #   * learnable rel: [pred (T), unc (T)] (rel computed and concatenated above)
        pred_per_expert = expert_block[:, :, : self.n_tasks]  # (B, M, T)
        self._last_expert_pred = pred_per_expert.detach()
        self._last_expert_pred_train = pred_per_expert

        if self.task_type == "regression":
            # Value-space fusion.
            fused = (alpha.unsqueeze(-1) * pred_per_expert).sum(dim=1)  # (B, T)
        else:
            # Classification — convert per-expert prob to logit, then weighted
            # sum in logit space, then return the logit (BCEWithLogits handles
            # sigmoid).
            p = pred_per_expert.clamp(self.eps, 1.0 - self.eps)
            logit = torch.log(p / (1.0 - p))  # (B, M, T)
            fused = (alpha.unsqueeze(-1) * logit).sum(dim=1)  # (B, T)
        return fused

    # ------------------------------------------------------------------ #
    # Inspection helpers — used by trainers/analysis scripts.
    # ------------------------------------------------------------------ #

    def get_last_alpha(self) -> Optional[torch.Tensor]:
        """Return the most recent softmax weights ``alpha``, shape (B, M)."""
        return self._last_alpha

    def get_last_reliability(self) -> Optional[torch.Tensor]:
        """Return the most recent learned per-expert reliability ``r_m`` of shape
        ``(B, M)`` — None if learnable_reliability was not enabled."""
        return self._last_reliability
