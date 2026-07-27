#!/usr/bin/env python3
"""Build endpoint-level metrics and routing summaries for ToxCast EAN runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.component_discovery import ComponentDiscovery
from src.core.registry import DATASETS, FEATURIZERS, MODELS


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "configs/analysis/toxcast_runs.json"
DEFAULT_OUT = ROOT / "results/analysis/toxcast/endpoints"
SEEDS = (42, 1337, 2024)


def finite_binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(y_true) & np.isfinite(y_score)
    yt = y_true[valid]
    ys = y_score[valid]
    if len(yt) < 2 or len(np.unique(yt)) < 2:
        return {"roc_auc": math.nan, "pr_auc": math.nan}
    roc = float(roc_auc_score(yt, ys))
    precision, recall, _ = precision_recall_curve(yt, ys)
    return {"roc_auc": roc, "pr_auc": float(auc(recall, precision))}


def label_counts(y: np.ndarray) -> dict[str, int | float]:
    valid = np.isfinite(y)
    n = int(valid.sum())
    n_pos = int((y[valid] == 1).sum())
    n_neg = int((y[valid] == 0).sum())
    return {
        "n_labeled": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "positive_rate": float(n_pos / n) if n else math.nan,
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def uniform_logit_fusion(expert_prob: np.ndarray) -> np.ndarray:
    p = np.clip(expert_prob, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    return sigmoid(logits.mean(axis=1))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else math.nan


def mode_with_agreement(values: list[str]) -> tuple[str, float]:
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value, count / len(values)


def target_names(config: dict[str, Any]) -> list[str]:
    loader = DATASETS.build(config["dataset"])
    frame = pd.read_csv(loader.mol_csv_path, nrows=0)
    return loader._resolve_target_cols(frame)


def infer_seed(
    run_dir: Path,
    batch_size: int,
    device: Any = "cpu",
    expected_tasks: Any = 617,
    expected_experts: Any = ("chemberta", "afp", "unimol", "pdv_rf"),
) -> dict[str, Any]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    experts = list(config["featurizer"]["params"]["experts"])
    if expected_experts is not None and experts != list(expected_experts):
        raise RuntimeError(f"Unexpected expert bank in {run_dir}: {experts}")

    records = list(DATASETS.build(config["dataset"]).load().records)
    records = FEATURIZERS.build(config["featurizer"])(records)
    names = target_names(config)
    n_tasks = len(names)
    if expected_tasks is not None and n_tasks != expected_tasks:
        raise RuntimeError(f"Expected {expected_tasks} endpoints, got {n_tasks}")

    device = torch.device(device)
    model = MODELS.build(config["model"])
    checkpoint = run_dir / "checkpoints/model.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    all_y: list[np.ndarray] = []
    all_prob: list[np.ndarray] = []
    all_alpha: list[np.ndarray] = []
    all_expert: list[np.ndarray] = []
    all_unc: list[np.ndarray] = []
    all_rel: list[np.ndarray] = []
    all_split: list[str] = []
    all_mol_id: list[str] = []

    token_width = 2 * n_tasks
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        features_np = np.stack([r.features for r in batch]).astype(np.float32)
        features = torch.from_numpy(features_np).to(device)
        with torch.no_grad():
            logits = model(features)
            alpha = model.get_last_alpha()
            expert_pred = model._last_expert_pred
            reliability = model.get_last_reliability()
        if alpha is None or expert_pred is None:
            raise RuntimeError(f"Missing per-endpoint alpha in {run_dir}")
        if alpha.ndim == 2:
            alpha = alpha.unsqueeze(-1).expand(-1, -1, n_tasks)
        elif alpha.ndim != 3:
            raise RuntimeError(f"Unexpected alpha shape {tuple(alpha.shape)} in {run_dir}")

        unc = np.stack(
            [
                features_np[:, m * token_width + n_tasks : (m + 1) * token_width]
                for m in range(len(experts))
            ],
            axis=1,
        )
        all_y.append(
            np.stack([np.atleast_1d(np.asarray(r.target, dtype=float)) for r in batch])
        )
        all_prob.append(torch.sigmoid(logits).cpu().numpy())
        all_alpha.append(alpha.cpu().numpy())
        all_expert.append(expert_pred.cpu().numpy())
        all_unc.append(unc)
        all_rel.append(
            reliability.cpu().numpy()
            if reliability is not None
            else np.full((len(batch), len(experts)), np.nan, dtype=np.float32)
        )
        all_split.extend(str((r.metadata or {}).get("split_tag")) for r in batch)
        all_mol_id.extend(str(r.mol_id) for r in batch)

    return {
        "config": config,
        "experts": experts,
        "target_names": names,
        "y": np.concatenate(all_y),
        "ean": np.concatenate(all_prob),
        "alpha": np.concatenate(all_alpha),
        "expert": np.concatenate(all_expert),
        "uncertainty": np.concatenate(all_unc),
        "reliability": np.concatenate(all_rel),
        "split": np.asarray(all_split),
        "mol_id": np.asarray(all_mol_id),
    }


def seed_rows(seed: int, inferred: dict[str, Any]) -> list[dict[str, Any]]:
    y = inferred["y"]
    ean = inferred["ean"]
    alpha = inferred["alpha"]
    expert_prob = inferred["expert"]
    uncertainty = inferred["uncertainty"]
    reliability = inferred["reliability"]
    splits = inferred["split"]
    experts = inferred["experts"]
    uniform = uniform_logit_fusion(expert_prob)
    rows: list[dict[str, Any]] = []

    for task_idx, endpoint in enumerate(inferred["target_names"]):
        row: dict[str, Any] = {"seed": seed, "task_idx": task_idx, "endpoint": endpoint}
        for split in ("train", "valid", "test"):
            split_mask = splits == split
            yt = y[split_mask, task_idx]
            for name, value in label_counts(yt).items():
                row[f"{split}_{name}"] = value
            if split == "train":
                continue

            systems = {experts[m]: expert_prob[split_mask, m, task_idx] for m in range(len(experts))}
            systems.update({"uniform": uniform[split_mask, task_idx], "ean": ean[split_mask, task_idx]})
            for system, score in systems.items():
                metrics = finite_binary_metrics(yt, score)
                row[f"{split}_{system}_roc_auc"] = metrics["roc_auc"]
                row[f"{split}_{system}_pr_auc"] = metrics["pr_auc"]

            expert_rocs = {m: row[f"{split}_{m}_roc_auc"] for m in experts}
            finite_rocs = {m: v for m, v in expert_rocs.items() if np.isfinite(v)}
            if finite_rocs:
                best = max(finite_rocs, key=finite_rocs.get)
                row[f"{split}_best_expert"] = best
                row[f"{split}_best_expert_roc_auc"] = finite_rocs[best]
                row[f"{split}_ean_delta_best_expert_roc_auc"] = (
                    row[f"{split}_ean_roc_auc"] - finite_rocs[best]
                )
            else:
                row[f"{split}_best_expert"] = "unscored"
                row[f"{split}_best_expert_roc_auc"] = math.nan
                row[f"{split}_ean_delta_best_expert_roc_auc"] = math.nan
            row[f"{split}_ean_delta_uniform_roc_auc"] = (
                row[f"{split}_ean_roc_auc"] - row[f"{split}_uniform_roc_auc"]
            )

            labeled = np.isfinite(yt)
            alpha_split = alpha[split_mask, :, task_idx]
            alpha_labeled = alpha_split[labeled]
            exp_labeled = expert_prob[split_mask, :, task_idx][labeled]
            unc_labeled = uncertainty[split_mask, :, task_idx][labeled]
            rel_labeled = reliability[split_mask][labeled]
            if len(alpha_labeled):
                mean_alpha = alpha_labeled.mean(axis=0)
                normalized_entropy = -np.sum(
                    np.clip(alpha_labeled, 1e-12, 1.0)
                    * np.log(np.clip(alpha_labeled, 1e-12, 1.0)),
                    axis=1,
                ) / np.log(len(experts))
                row[f"{split}_routing_entropy"] = float(normalized_entropy.mean())
                row[f"{split}_dominant_expert"] = experts[int(mean_alpha.argmax())]
                row[f"{split}_expert_disagreement_std"] = float(exp_labeled.std(axis=1).mean())
                pairwise = [
                    np.abs(exp_labeled[:, i] - exp_labeled[:, j])
                    for i in range(len(experts))
                    for j in range(i + 1, len(experts))
                ]
                row[f"{split}_expert_disagreement_pair_abs"] = float(np.stack(pairwise).mean())
                for m, expert in enumerate(experts):
                    row[f"{split}_alpha_{expert}"] = float(mean_alpha[m])
                    row[f"{split}_uncertainty_{expert}"] = float(unc_labeled[:, m].mean())
                    row[f"{split}_reliability_{expert}"] = float(rel_labeled[:, m].mean())
            else:
                row[f"{split}_routing_entropy"] = math.nan
                row[f"{split}_dominant_expert"] = "unscored"
                row[f"{split}_expert_disagreement_std"] = math.nan
                row[f"{split}_expert_disagreement_pair_abs"] = math.nan
                for expert in experts:
                    row[f"{split}_alpha_{expert}"] = math.nan
                    row[f"{split}_uncertainty_{expert}"] = math.nan
                    row[f"{split}_reliability_{expert}"] = math.nan
        rows.append(row)
    return rows


def summarize(by_seed: pd.DataFrame, experts: list[str]) -> pd.DataFrame:
    categorical = {"valid_best_expert", "test_best_expert", "valid_dominant_expert", "test_dominant_expert"}
    identity = {"seed", "task_idx", "endpoint"}
    numeric = [
        c for c in by_seed.columns
        if c not in identity | categorical and pd.api.types.is_numeric_dtype(by_seed[c])
    ]
    rows: list[dict[str, Any]] = []
    for (task_idx, endpoint), group in by_seed.groupby(["task_idx", "endpoint"], sort=True):
        row: dict[str, Any] = {"task_idx": task_idx, "endpoint": endpoint}
        for column in numeric:
            values = group[column].astype(float)
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std"] = float(values.std(ddof=0))
        for column in categorical:
            value, agreement = mode_with_agreement(group[column].astype(str).tolist())
            row[f"{column}_mode"] = value
            row[f"{column}_seed_agreement"] = agreement

        vectors = group[[f"valid_alpha_{e}" for e in experts]].to_numpy(float)
        similarities = [cosine(vectors[i], vectors[j]) for i in range(3) for j in range(i + 1, 3)]
        row["valid_alpha_seed_cosine_mean"] = float(np.nanmean(similarities))
        vectors = group[[f"test_alpha_{e}" for e in experts]].to_numpy(float)
        similarities = [cosine(vectors[i], vectors[j]) for i in range(3) for j in range(i + 1, 3)]
        row["test_alpha_seed_cosine_mean"] = float(np.nanmean(similarities))
        rows.append(row)

    return pd.DataFrame(rows).sort_values("task_idx").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--reuse-by-seed",
        action="store_true",
        help=(
            "Reuse output/endpoint_audit_by_seed.csv after a completed inference "
            "pass. The cached file must contain all expected seeds."
        ),
    )
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    run_dirs = {int(seed): ROOT / path for seed, path in manifest["ean"]["run_dirs"].items()}
    if set(run_dirs) != set(SEEDS):
        raise RuntimeError(f"Expected seeds {SEEDS}, got {sorted(run_dirs)}")

    ComponentDiscovery("src").discover_all()
    cached_by_seed = args.output / "endpoint_audit_by_seed.csv"
    if args.reuse_by_seed:
        if not cached_by_seed.exists():
            raise FileNotFoundError(f"Missing cached audit: {cached_by_seed}")
        by_seed = pd.read_csv(cached_by_seed)
        cached_seeds = set(by_seed["seed"].astype(int).unique())
        if cached_seeds != set(SEEDS):
            raise RuntimeError(
                f"Expected cached seeds {SEEDS}, got {sorted(cached_seeds)}"
            )
        experts = list(
            yaml.safe_load((run_dirs[SEEDS[0]] / "config.yaml").read_text())[
                "featurizer"
            ]["params"]["experts"]
        )
        by_seed = by_seed.sort_values(["task_idx", "seed"]).reset_index(drop=True)
        print(f"[audit] reused {cached_by_seed.relative_to(ROOT)}", flush=True)
    else:
        all_rows: list[dict[str, Any]] = []
        experts: list[str] | None = None
        for seed in SEEDS:
            print(f"[audit] inference seed={seed}: {run_dirs[seed]}", flush=True)
            inferred = infer_seed(run_dirs[seed], args.batch_size)
            experts = inferred["experts"]
            all_rows.extend(seed_rows(seed, inferred))
        by_seed = pd.DataFrame(all_rows).sort_values(
            ["task_idx", "seed"]
        ).reset_index(drop=True)
    summary = summarize(by_seed, experts or [])
    by_seed.to_csv(args.output / "endpoint_audit_by_seed.csv", index=False)
    summary.to_csv(args.output / "endpoint_audit_summary.csv", index=False)
    metadata = {
        "manifest": str(manifest_path.relative_to(ROOT)),
        "run_dirs": {str(k): str(v.relative_to(ROOT)) for k, v in run_dirs.items()},
        "experts": experts,
        "n_endpoints": int(len(summary)),
    }
    (args.output / "audit_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[audit] wrote {args.output.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
