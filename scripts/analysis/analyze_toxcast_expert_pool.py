#!/usr/bin/env python3
"""Analyze ToxCast expert removal and router refitting.

This script deliberately separates three systems for each removed expert:

* uniform-3: equal logit-space fusion of the retained experts;
* unexpected missing: mask the expert from the trained four-expert router and
  renormalize its remaining routing weights without refitting;
* planned refit: refit EAN on the corresponding three-expert OOF evidence.

All four removals and all three formal seeds are reported.  No removal is
selected according to test performance.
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


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.intervene_toxcast_experts import mask_expert  # noqa: E402
from scripts.analysis.toxcast_endpoint_audit import (  # noqa: E402
    finite_binary_metrics,
    infer_seed,
    uniform_logit_fusion,
)
from src.core.component_discovery import ComponentDiscovery  # noqa: E402


EXPERTS = ("chemberta", "afp", "unimol", "pdv_rf")
SEEDS = (42, 1337, 2024)
DEFAULT_MANIFEST = ROOT / "configs/analysis/toxcast_runs.json"
DEFAULT_RUN_ROOT = (
    ROOT
    / "results/ablations/expert_pool"
)
DEFAULT_OUTPUT = ROOT / "results/analysis/toxcast/expert_pool"


def locate_run(run_root: Path, removed: str, seed: int) -> Path:
    candidates = sorted(
        (run_root / f"without_{removed}").glob(
            f"*_ean_toxcast_without_{removed}_seed{seed}"
        )
    )
    completed = [
        path
        for path in candidates
        if (path / "metrics.json").exists()
        and (path / "checkpoints/model.pt").exists()
    ]
    if len(completed) != 1:
        raise RuntimeError(
            f"Expected one completed run for without_{removed} seed {seed}, "
            f"found {completed}"
        )
    return completed[0]


def task_metrics(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    task_names: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_index, endpoint in enumerate(task_names):
        row: dict[str, Any] = {"task_idx": task_index, "endpoint": endpoint}
        for name, values in predictions.items():
            row[f"{name}_roc_auc"] = finite_binary_metrics(
                labels[:, task_index], values[:, task_index]
            )["roc_auc"]
        rows.append(row)
    return rows


def normalized_entropy(alpha: np.ndarray, labels: np.ndarray) -> float:
    # Convert (molecule, expert, task) to (molecule, task, expert) before
    # applying the molecule--task label mask so each retained row is one route.
    values = np.transpose(alpha, (0, 2, 1))[np.isfinite(labels)]
    values = np.clip(values, 1e-12, 1.0)
    if not len(values):
        return math.nan
    return float((-(values * np.log(values)).sum(axis=1) / np.log(alpha.shape[1])).mean())


def bootstrap_interval(values: np.ndarray, seed: int, n_boot: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(draws, (0.025, 0.975)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    manifest_path = args.manifest.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    ComponentDiscovery("src").discover_all()
    manifest = json.loads(manifest_path.read_text())
    full_runs = {
        int(seed): ROOT / path
        for seed, path in manifest["ean"]["run_dirs"].items()
    }
    if set(full_runs) != set(SEEDS):
        raise RuntimeError(f"Expected seeds {SEEDS}, got {sorted(full_runs)}")

    raw_rows: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    entropy_rows: list[dict[str, Any]] = []
    full_cache: dict[int, dict[str, Any]] = {}

    for seed in SEEDS:
        full_cache[seed] = infer_seed(full_runs[seed], args.batch_size)

    for removed_index, removed in enumerate(EXPERTS):
        retained = tuple(expert for expert in EXPERTS if expert != removed)
        for seed in SEEDS:
            run_dir = locate_run(run_root, removed, seed)
            full = full_cache[seed]
            reduced = infer_seed(
                run_dir,
                args.batch_size,
                expected_experts=retained,
            )
            if not np.array_equal(full["mol_id"], reduced["mol_id"]):
                raise RuntimeError(f"Molecule order mismatch: {removed}, seed {seed}")
            if not np.array_equal(full["split"], reduced["split"]):
                raise RuntimeError(f"Split mismatch: {removed}, seed {seed}")
            split_mask = reduced["split"] == "test"
            labels = reduced["y"][split_mask]
            predictions = {
                "full_ean4": full["ean"][split_mask],
                "uniform3": uniform_logit_fusion(reduced["expert"][split_mask]),
                "unexpected_missing": mask_expert(
                    full["alpha"][split_mask],
                    full["expert"][split_mask],
                    removed_index,
                ),
                "planned_refit": reduced["ean"][split_mask],
            }
            rows = task_metrics(labels, predictions, reduced["target_names"])
            for row in rows:
                row.update(
                    {
                        "removed_expert": removed,
                        "retained_experts": ",".join(retained),
                        "seed": seed,
                    }
                )
            raw_rows.extend(rows)
            entropy_rows.append(
                {
                    "removed_expert": removed,
                    "seed": seed,
                    "planned_refit_normalized_entropy": normalized_entropy(
                        reduced["alpha"][split_mask], labels
                    ),
                }
            )
            run_records.append(
                {
                    "removed_expert": removed,
                    "seed": seed,
                    "run_dir": str(run_dir.relative_to(ROOT)),
                    "retained_experts": list(retained),
                }
            )

    raw = pd.DataFrame(raw_rows)
    raw.to_csv(output / "endpoint_metrics_by_seed.csv", index=False)
    pd.DataFrame(entropy_rows).to_csv(output / "routing_entropy_by_seed.csv", index=False)

    systems = ("full_ean4", "uniform3", "unexpected_missing", "planned_refit")
    seed_summary_rows: list[dict[str, Any]] = []
    for (removed, seed), group in raw.groupby(["removed_expert", "seed"], sort=False):
        row: dict[str, Any] = {"removed_expert": removed, "seed": seed}
        for system in systems:
            row[f"{system}_macro_roc_auc"] = float(group[f"{system}_roc_auc"].mean())
        row["refit_minus_uniform3"] = (
            row["planned_refit_macro_roc_auc"] - row["uniform3_macro_roc_auc"]
        )
        row["refit_minus_unexpected"] = (
            row["planned_refit_macro_roc_auc"]
            - row["unexpected_missing_macro_roc_auc"]
        )
        row["refit_minus_full"] = (
            row["planned_refit_macro_roc_auc"] - row["full_ean4_macro_roc_auc"]
        )
        seed_summary_rows.append(row)
    seed_summary = pd.DataFrame(seed_summary_rows)
    seed_summary.to_csv(output / "macro_metrics_by_seed.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for removed, group in raw.groupby("removed_expert", sort=False):
        row: dict[str, Any] = {"removed_expert": removed}
        seed_group = seed_summary[seed_summary["removed_expert"] == removed]
        for system in systems:
            column = f"{system}_macro_roc_auc"
            row[f"{column}_mean"] = float(seed_group[column].mean())
            row[f"{column}_std"] = float(seed_group[column].std(ddof=1))
        for delta_name, left, right in (
            ("refit_minus_uniform3", "planned_refit", "uniform3"),
            ("refit_minus_unexpected", "planned_refit", "unexpected_missing"),
            ("refit_minus_full", "planned_refit", "full_ean4"),
        ):
            # Average each endpoint across seeds before the paired endpoint bootstrap.
            paired = group.groupby("task_idx")[[f"{left}_roc_auc", f"{right}_roc_auc"]].mean()
            differences = (paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy(float)
            low, high = bootstrap_interval(
                differences,
                seed=20260720 + EXPERTS.index(removed) * 10,
                n_boot=args.n_bootstrap,
            )
            row[f"{delta_name}_endpoint_mean"] = float(np.nanmean(differences))
            row[f"{delta_name}_ci_low"] = low
            row[f"{delta_name}_ci_high"] = high
            row[f"{delta_name}_n_endpoints"] = int(np.isfinite(differences).sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "expert_removal_summary.csv", index=False)

    manifest = {
        "protocol": "toxcast_expert_pool_adaptation",
        "all_removals_reported": True,
        "seeds": list(SEEDS),
        "systems": list(systems),
        "fusion_space": "classification logits",
        "bootstrap": {
            "unit": "endpoint after seed averaging",
            "draws": args.n_bootstrap,
            "interval": "percentile 95%",
        },
        "run_records": run_records,
    }
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
