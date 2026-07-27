#!/usr/bin/env python3
"""Functionally test ToxCast EAN routing by suppressing or shuffling experts.

For each current main-table seed, the script restores the trained EAN and
reconstructs per-molecule, per-endpoint expert probabilities and routing
weights.  Two inference-only interventions are evaluated:

1. ``mask``: set one expert's alpha to zero and renormalize the other experts;
2. ``shuffle``: preserve alpha and the expert's marginal prediction
   distribution, but permute that expert's molecule assignments within split.

No model is retrained and no endpoint is selected using test performance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.toxcast_endpoint_audit import (  # noqa: E402
    SEEDS,
    finite_binary_metrics,
    infer_seed,
    sigmoid,
)


EXPERTS = ("chemberta", "afp", "unimol", "pdv_rf")
DEFAULT_MANIFEST = ROOT / "configs/analysis/toxcast_runs.json"
DEFAULT_METADATA = (
    ROOT
    / "results/analysis/toxcast/endpoints"
    / "toxcast_endpoint_biology_metadata.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "results/analysis/toxcast/endpoints"
    / "expert_intervention"
)


def fuse(alpha: np.ndarray, expert_prob: np.ndarray) -> np.ndarray:
    """Return classification probabilities from logit-space expert fusion."""
    probability = np.clip(expert_prob, 1e-6, 1.0 - 1e-6)
    logits = np.log(probability / (1.0 - probability))
    return sigmoid((alpha * logits).sum(axis=1))


def mask_expert(alpha: np.ndarray, expert_prob: np.ndarray, index: int) -> np.ndarray:
    masked = alpha.copy()
    masked[:, index, :] = 0.0
    denominator = masked.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0):
        raise RuntimeError(f"Expert mask {index} removed all routing mass")
    masked /= denominator
    return fuse(masked, expert_prob)


def shuffle_expert(
    alpha: np.ndarray,
    expert_prob: np.ndarray,
    index: int,
    permutation: np.ndarray,
) -> np.ndarray:
    shuffled = expert_prob.copy()
    shuffled[:, index, :] = expert_prob[permutation, index, :]
    return fuse(alpha, shuffled)


def bootstrap_mean(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan
    means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def seed_rows(seed: int, inferred: dict[str, Any]) -> list[dict[str, Any]]:
    experts = tuple(inferred["experts"])
    if experts != EXPERTS:
        raise RuntimeError(f"Unexpected expert order: {experts}")

    y = inferred["y"]
    alpha = inferred["alpha"]
    expert_prob = inferred["expert"]
    ean = inferred["ean"]
    split_tags = inferred["split"]
    endpoints = inferred["target_names"]
    rows: list[dict[str, Any]] = []

    for split_index, split in enumerate(("valid", "test")):
        split_mask = split_tags == split
        split_y = y[split_mask]
        split_alpha = alpha[split_mask]
        split_expert = expert_prob[split_mask]
        split_ean = ean[split_mask]

        reconstructed = fuse(split_alpha, split_expert)
        max_error = float(np.max(np.abs(reconstructed - split_ean)))
        if max_error > 2e-6:
            raise RuntimeError(
                f"Fusion reconstruction mismatch seed={seed} split={split}: "
                f"max_abs_error={max_error}"
            )

        for expert_index, expert in enumerate(experts):
            masked = mask_expert(split_alpha, split_expert, expert_index)
            rng = np.random.default_rng(seed * 100 + split_index * 10 + expert_index)
            permutation = rng.permutation(len(split_y))
            shuffled = shuffle_expert(
                split_alpha,
                split_expert,
                expert_index,
                permutation,
            )

            for task_index, endpoint in enumerate(endpoints):
                labels = split_y[:, task_index]
                labeled = np.isfinite(labels)
                n_pos = int((labels[labeled] == 1).sum())
                n_neg = int((labels[labeled] == 0).sum())
                full_roc = finite_binary_metrics(
                    labels, split_ean[:, task_index]
                )["roc_auc"]
                masked_roc = finite_binary_metrics(
                    labels, masked[:, task_index]
                )["roc_auc"]
                shuffled_roc = finite_binary_metrics(
                    labels, shuffled[:, task_index]
                )["roc_auc"]
                mean_alpha = (
                    float(split_alpha[labeled, expert_index, task_index].mean())
                    if labeled.any()
                    else math.nan
                )
                rows.append(
                    {
                        "seed": seed,
                        "split": split,
                        "task_idx": task_index,
                        "endpoint": endpoint,
                        "expert": expert,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "alpha_mean": mean_alpha,
                        "full_roc_auc": full_roc,
                        "masked_roc_auc": masked_roc,
                        "mask_drop_roc_auc": full_roc - masked_roc,
                        "shuffled_roc_auc": shuffled_roc,
                        "shuffle_drop_roc_auc": full_roc - shuffled_roc,
                    }
                )
    return rows


def summarize_seeds(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "task_idx", "endpoint", "expert"]
    numeric = [
        "n_pos",
        "n_neg",
        "alpha_mean",
        "full_roc_auc",
        "masked_roc_auc",
        "mask_drop_roc_auc",
        "shuffled_roc_auc",
        "shuffle_drop_roc_auc",
    ]
    grouped = raw.groupby(keys, sort=True, dropna=False)
    summary = grouped[numeric].mean().add_suffix("_mean")
    standard = grouped[numeric].std(ddof=1).add_suffix("_std")
    counts = grouped["mask_drop_roc_auc"].count().rename("n_scored_seeds")
    return pd.concat([summary, standard, counts], axis=1).reset_index()


def mechanism_summary(
    test: pd.DataFrame,
    rng: np.random.Generator,
    n_boot: int,
) -> pd.DataFrame:
    rows = []
    for (category, expert), group in test.groupby(
        ["mechanism_category", "expert"], sort=True
    ):
        mask_values = group["mask_drop_roc_auc_mean"].to_numpy(float)
        shuffle_values = group["shuffle_drop_roc_auc_mean"].to_numpy(float)
        mask_ci = bootstrap_mean(mask_values, rng, n_boot)
        shuffle_ci = bootstrap_mean(shuffle_values, rng, n_boot)
        rows.append(
            {
                "mechanism_category": category,
                "expert": expert,
                "n_endpoints": int(group["mask_drop_roc_auc_mean"].notna().sum()),
                "alpha_mean": group["alpha_mean_mean"].mean(),
                "mask_drop_mean": np.nanmean(mask_values),
                "mask_drop_ci_low": mask_ci[0],
                "mask_drop_ci_high": mask_ci[1],
                "mask_harm_fraction": float(np.nanmean(mask_values > 0)),
                "shuffle_drop_mean": np.nanmean(shuffle_values),
                "shuffle_drop_ci_low": shuffle_ci[0],
                "shuffle_drop_ci_high": shuffle_ci[1],
                "shuffle_harm_fraction": float(np.nanmean(shuffle_values > 0)),
            }
        )
    return pd.DataFrame(rows)


def functional_statistics(test: pd.DataFrame) -> dict[str, Any]:
    complete = test.dropna(
        subset=["alpha_mean_mean", "mask_drop_roc_auc_mean", "shuffle_drop_roc_auc_mean"]
    ).copy()
    complete["alpha_centered"] = complete["alpha_mean_mean"] - complete.groupby(
        "endpoint"
    )["alpha_mean_mean"].transform("mean")
    complete["mask_drop_centered"] = complete["mask_drop_roc_auc_mean"] - complete.groupby(
        "endpoint"
    )["mask_drop_roc_auc_mean"].transform("mean")
    complete["shuffle_drop_centered"] = complete[
        "shuffle_drop_roc_auc_mean"
    ] - complete.groupby("endpoint")["shuffle_drop_roc_auc_mean"].transform("mean")

    mask_rho, mask_p = spearmanr(
        complete["alpha_centered"], complete["mask_drop_centered"]
    )
    shuffle_rho, shuffle_p = spearmanr(
        complete["alpha_centered"], complete["shuffle_drop_centered"]
    )

    preferred_differences = []
    preferred_rows = []
    for endpoint, group in complete.groupby("endpoint"):
        if len(group) != len(EXPERTS):
            continue
        preferred_index = group["alpha_mean_mean"].idxmax()
        preferred = group.loc[preferred_index]
        others = group.drop(preferred_index)
        difference = preferred["mask_drop_roc_auc_mean"] - others[
            "mask_drop_roc_auc_mean"
        ].mean()
        preferred_differences.append(float(difference))
        preferred_rows.append(
            {
                "endpoint": endpoint,
                "preferred_expert": preferred["expert"],
                "preferred_alpha": preferred["alpha_mean_mean"],
                "preferred_mask_drop": preferred["mask_drop_roc_auc_mean"],
                "other_experts_mask_drop_mean": others[
                    "mask_drop_roc_auc_mean"
                ].mean(),
                "preferred_minus_others": difference,
            }
        )
    preferred = np.asarray(preferred_differences, dtype=float)
    preferred_test = wilcoxon(
        preferred,
        alternative="greater",
        zero_method="wilcox",
    )
    preferred_frame = pd.DataFrame(preferred_rows)

    return {
        "n_endpoint_expert_cells": int(len(complete)),
        "within_endpoint_alpha_vs_mask_drop": {
            "spearman_rho": float(mask_rho),
            "p_value": float(mask_p),
        },
        "within_endpoint_alpha_vs_shuffle_drop": {
            "spearman_rho": float(shuffle_rho),
            "p_value": float(shuffle_p),
        },
        "preferred_expert_mask_test": {
            "n_endpoints": int(len(preferred)),
            "preferred_minus_other_mean_drop": float(preferred.mean()),
            "preferred_expert_larger_drop_fraction": float(np.mean(preferred > 0)),
            "one_sided_wilcoxon_statistic": float(preferred_test.statistic),
            "one_sided_wilcoxon_p": float(preferred_test.pvalue),
        },
        "preferred_rows": preferred_frame,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    metadata_path = args.metadata.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    run_dirs = {
        int(seed): ROOT / path
        for seed, path in manifest["ean"]["run_dirs"].items()
    }
    if set(run_dirs) != set(SEEDS):
        raise RuntimeError(f"Expected seeds {SEEDS}, got {sorted(run_dirs)}")

    from src.core.component_discovery import ComponentDiscovery

    ComponentDiscovery("src").discover_all()
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        print(f"[intervention] inference seed={seed}: {run_dirs[seed]}", flush=True)
        inferred = infer_seed(run_dirs[seed], args.batch_size)
        rows.extend(seed_rows(seed, inferred))

    raw = pd.DataFrame(rows)
    summary = summarize_seeds(raw)
    metadata = pd.read_csv(metadata_path)
    biology_columns = [
        "task_idx",
        "endpoint",
        "mapping_method",
        "mapping_confidence",
        "mechanism_category",
        "assay_source_name",
        "target_gene_symbols",
    ]
    summary = summary.merge(
        metadata[biology_columns], on=["task_idx", "endpoint"], how="left"
    )
    summary["assay_cluster"] = summary["assay_source_name"].fillna(
        summary["endpoint"].str.split("_").str[0]
    )

    test = summary[
        (summary["split"] == "test")
        & (summary["mapping_method"] != "unresolved")
        & summary["full_roc_auc_mean"].notna()
    ].copy()
    rng = np.random.default_rng(args.seed)
    mechanisms = mechanism_summary(test, rng, args.bootstrap)
    functional = functional_statistics(test)
    preferred = functional.pop("preferred_rows")

    raw.to_csv(output / "expert_intervention_by_seed.csv", index=False)
    summary.to_csv(output / "expert_intervention_summary.csv", index=False)
    mechanisms.to_csv(output / "expert_intervention_by_mechanism.csv", index=False)
    preferred.to_csv(output / "preferred_expert_intervention.csv", index=False)

    exact_test = test[test["mapping_method"] == "exact_endpoint_name"]
    exact_functional = functional_statistics(exact_test)
    exact_functional.pop("preferred_rows")
    statistics = {
        "source_manifest": str(manifest_path.relative_to(ROOT)),
        "source_metadata": str(metadata_path.relative_to(ROOT)),
        "interventions": {
            "mask": "alpha_m=0 followed by renormalization over remaining experts",
            "shuffle": "expert predictions permuted across molecules within split; alpha unchanged",
        },
        "mapped_test_endpoints": int(test["endpoint"].nunique()),
        "all_mapped": functional,
        "exact_endpoint_name_only": exact_functional,
        "bootstrap_resamples": args.bootstrap,
        "random_seed": args.seed,
    }
    (output / "expert_intervention_statistics.json").write_text(
        json.dumps(statistics, indent=2) + "\n"
    )

    preferred_stats = functional["preferred_expert_mask_test"]
    lines = [
        "# ToxCast Expert Intervention",
        "",
        "The current main-table ToxCast EAN checkpoints are evaluated without retraining.",
        "",
        "## Functional alignment",
        "",
        (
            f"- Within endpoint, alpha versus mask-induced ROC-AUC drop: "
            f"Spearman rho={functional['within_endpoint_alpha_vs_mask_drop']['spearman_rho']:.3f} "
            f"(p={functional['within_endpoint_alpha_vs_mask_drop']['p_value']:.3g})."
        ),
        (
            f"- Within endpoint, alpha versus shuffle-induced ROC-AUC drop: "
            f"Spearman rho={functional['within_endpoint_alpha_vs_shuffle_drop']['spearman_rho']:.3f} "
            f"(p={functional['within_endpoint_alpha_vs_shuffle_drop']['p_value']:.3g})."
        ),
        (
            f"- Masking the highest-alpha expert causes a larger ROC-AUC decrease than masking "
            f"the other experts on {preferred_stats['preferred_expert_larger_drop_fraction']:.1%} "
            f"of {preferred_stats['n_endpoints']} endpoints; mean difference="
            f"{preferred_stats['preferred_minus_other_mean_drop']:.4f}, one-sided "
            f"Wilcoxon p={preferred_stats['one_sided_wilcoxon_p']:.3g}."
        ),
        "",
        "## Interpretation",
        "",
        "Positive alignment supports that routing weights track functionally useful expert information.",
        "Masking remains an inference intervention, not a chemical causal experiment.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(statistics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
