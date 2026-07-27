#!/usr/bin/env python3
"""Export and analyse held-out ToxCast routing evidence for EAN.

This script reads the released ToxCast run manifest.
It reloads each checkpoint, performs a CPU forward pass, and writes only
held-out (validation/test) evidence.  Learned reliability is exported at its
native granularity: one scalar per molecule and expert.  It is repeated in the
labelled long table solely to align it with endpoint-specific outcomes and must
not be interpreted as a calibrated molecule--endpoint error probability.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.component_discovery import ComponentDiscovery  # noqa: E402
from src.core.registry import DATASETS, FEATURIZERS, MODELS, SPLITTERS  # noqa: E402


DEFAULT_MANIFEST = ROOT / "results/analysis/toxcast/endpoints/audit_manifest.json"
DEFAULT_OUT = ROOT / "results/analysis/toxcast/routing"


def endpoint_names(config: dict) -> list[str]:
    loader_cfg = config["dataset"]["params"]
    short = loader_cfg["name"].lower().replace("ogbg-mol", "")
    if short == "lipo":
        short = "lipophilicity"
    path = ROOT / loader_cfg.get("data_root", "data/external/ogb") / short / "mapping/mol.csv.gz"
    cols = list(pd.read_csv(path, nrows=1).columns)
    return [c for c in cols if c not in {"smiles", "mol_id"}]


def build_splits(config: dict):
    records = DATASETS.build(config["dataset"]).load().records
    splitter_cfg = dict(config["splitter"])
    splitter = SPLITTERS.build(splitter_cfg)
    train, valid, test = splitter.split(records)
    featurizer = FEATURIZERS.build(config["featurizer"])
    return {
        "valid": featurizer(valid) if valid else [],
        "test": featurizer(test) if test else [],
    }, featurizer


def batched_forward(model, records, batch_size: int):
    fused, alpha, pred, rel = [], [], [], []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        x = torch.as_tensor(np.stack([r.features for r in batch]), dtype=torch.float32)
        with torch.no_grad():
            z = model(x)
            fused.append(torch.sigmoid(z).cpu().numpy())
            alpha.append(model.get_last_alpha().cpu().numpy())
            pred.append(model._last_expert_pred.cpu().numpy())
            rr = model.get_last_reliability()
            rel.append(rr.cpu().numpy() if rr is not None else np.full((len(batch), pred[-1].shape[1]), np.nan))
    return tuple(np.concatenate(v, axis=0) for v in (fused, alpha, pred, rel))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0)


def export_seed(run_dir: Path, seed: int, out: Path, batch_size: int):
    with (run_dir / "config.yaml").open() as f:
        config = yaml.safe_load(f)
    experts = config["featurizer"]["params"]["experts"]
    endpoints = endpoint_names(config)
    splits, featurizer = build_splits(config)

    model = MODELS.build(config["model"])
    ckpt = run_dir / "checkpoints/model.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()

    summary_rows, long_parts, matrix_parts = [], [], []
    for split, records in splits.items():
        fused, alpha, pred, rel = batched_forward(model, records, batch_size)
        # Native shapes: alpha/pred=(N,M,T), reliability=(N,M).
        uncertainty = np.stack(
            [[featurizer._lookup_one(e, split, str(r.mol_id))[1] for e in experts] for r in records]
        ).transpose(0, 1, 2)
        labels = np.stack([np.asarray(r.target, dtype=float) for r in records])
        mol_ids = np.asarray([str(r.mol_id) for r in records])
        smiles = np.asarray([r.smiles for r in records])
        ogb_idx = np.asarray([(r.metadata or {}).get("ogb_idx", -1) for r in records])

        np.savez_compressed(
            out / f"heldout_tensor_seed{seed}_{split}.npz",
            mol_id=mol_ids, smiles=smiles, ogb_idx=ogb_idx,
            endpoint=np.asarray(endpoints), expert=np.asarray(experts), label=labels,
            expert_prediction=pred, expert_uncertainty=uncertainty,
            learned_reliability=rel, alpha=alpha, fused_prediction=fused,
        )

        for m, expert in enumerate(experts):
            summary_rows.append({
                "seed": seed, "split": split, "expert": expert,
                "n_molecules": len(records), "n_endpoints": len(endpoints),
                "reliability_mean": float(np.mean(rel[:, m])),
                "reliability_sd": float(np.std(rel[:, m])),
                "alpha_mean": float(np.mean(alpha[:, m, :])),
                "alpha_sd": float(np.std(alpha[:, m, :])),
            })

            valid_i, valid_t = np.where(np.isfinite(labels))
            pp = np.clip(pred[valid_i, m, valid_t], 1e-7, 1 - 1e-7)
            yy = labels[valid_i, valid_t]
            bce = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
            part = pd.DataFrame({
                "seed": seed, "split": split, "mol_id": mol_ids[valid_i],
                "ogb_idx": ogb_idx[valid_i], "endpoint_idx": valid_t,
                "endpoint": np.asarray(endpoints)[valid_t], "expert": expert,
                "label": yy, "prediction": pp,
                "uncertainty": uncertainty[valid_i, m, valid_t],
                "prediction_entropy": binary_entropy(pp),
                "learned_reliability": rel[valid_i, m],
                "alpha": alpha[valid_i, m, valid_t], "bce_loss": bce,
                "absolute_error": np.abs(pp - yy),
            })
            long_parts.append(part)

        if split == "test":
            # Complete matrix retained separately for variance decomposition.
            matrix_parts.append((seed, alpha, mol_ids, endpoints, experts))

    pd.DataFrame(summary_rows).to_csv(out / f"native_score_summary_seed{seed}.csv", index=False)
    pd.concat(long_parts, ignore_index=True).to_parquet(out / f"heldout_labelled_pairs_seed{seed}.parquet", index=False)
    return matrix_parts


def within_group_rank(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(["seed", "expert", "endpoint_idx"], observed=True)[col].rank(pct=True, method="average")


def score_statistics(df: pd.DataFrame):
    # reliability high=putatively reliable; entropy confidence high=putatively reliable.
    df = df.copy()
    df["entropy_confidence"] = 1.0 - df["prediction_entropy"]
    df["rel_rank_within_endpoint"] = within_group_rank(df, "learned_reliability")
    df["entropy_rank_within_endpoint"] = within_group_rank(df, "entropy_confidence")

    corr_rows = []
    for expert, g in df.groupby("expert", observed=True):
        for score in ["learned_reliability", "entropy_confidence", "rel_rank_within_endpoint", "entropy_rank_within_endpoint"]:
            rho, p = spearmanr(g[score], -g["bce_loss"], nan_policy="omit")
            corr_rows.append({"expert": expert, "score": score, "rho_vs_negative_bce": rho, "p_value": p, "n": len(g)})
    for score in ["rel_rank_within_endpoint", "entropy_rank_within_endpoint"]:
        rho, p = spearmanr(df[score], -df["bce_loss"], nan_policy="omit")
        corr_rows.append({"expert": "pooled_within_endpoint", "score": score, "rho_vs_negative_bce": rho, "p_value": p, "n": len(df)})

    quant_rows = []
    for score in ["rel_rank_within_endpoint", "entropy_rank_within_endpoint"]:
        q = pd.qcut(df[score], 5, labels=False, duplicates="drop") + 1
        tmp = df.assign(quintile=q).groupby(["expert", "quintile"], observed=True)["bce_loss"].agg(["mean", "median", "count"]).reset_index()
        tmp.insert(1, "score", score)
        quant_rows.append(tmp)

    coverage_rows = []
    for expert, g in df.groupby("expert", observed=True):
        for score in ["rel_rank_within_endpoint", "entropy_rank_within_endpoint"]:
            gs = g.sort_values(score, ascending=False)
            for coverage in np.linspace(0.1, 1.0, 10):
                n = max(1, int(round(len(gs) * coverage)))
                coverage_rows.append({"expert": expert, "score": score, "coverage": coverage, "mean_bce": gs.iloc[:n]["bce_loss"].mean(), "n": n})
    return pd.DataFrame(corr_rows), pd.concat(quant_rows, ignore_index=True), pd.DataFrame(coverage_rows), df


def endpoint_level_correlations(df: pd.DataFrame, min_labelled: int = 20) -> pd.DataFrame:
    """Summarize confidence--loss alignment within each endpoint and seed."""
    rows = []
    score_map = {
        "Learned reliability": "learned_reliability",
        "Entropy confidence": "entropy_confidence",
    }
    grouped = df.groupby(["seed", "expert", "endpoint_idx"], observed=True, sort=True)
    for (seed, expert, endpoint_idx), group in grouped:
        if len(group) < min_labelled:
            continue
        for method, column in score_map.items():
            rho, _ = spearmanr(group[column], -group["bce_loss"], nan_policy="omit")
            rows.append({
                "seed": int(seed),
                "expert": expert,
                "endpoint_idx": int(endpoint_idx),
                "method": method,
                "rho": float(rho),
                "n": int(len(group)),
            })
    return pd.DataFrame(rows)


def variance_decomposition(out: Path, seeds: list[int]):
    arrays = []
    experts = endpoints = mol_ids = None
    for seed in seeds:
        with np.load(out / f"heldout_tensor_seed{seed}_test.npz", allow_pickle=True) as d:
            arrays.append(d["alpha"])
            if experts is None:
                experts, endpoints, mol_ids = d["expert"].astype(str), d["endpoint"].astype(str), d["mol_id"].astype(str)
            else:
                if not np.array_equal(mol_ids, d["mol_id"].astype(str)):
                    raise ValueError("Test molecule order differs across seeds; cannot average matrices safely.")
    a = np.mean(arrays, axis=0)  # N,M,T
    rows = []
    for m, expert in enumerate(experts):
        x = a[:, m, :]
        grand = x.mean()
        mol_effect = x.mean(axis=1, keepdims=True) - grand
        ep_effect = x.mean(axis=0, keepdims=True) - grand
        residual = x - grand - mol_effect - ep_effect
        ss_total = np.sum((x - grand) ** 2)
        components = {
            "molecule": x.shape[1] * np.sum(mol_effect ** 2),
            "endpoint": x.shape[0] * np.sum(ep_effect ** 2),
            "molecule_endpoint_residual": np.sum(residual ** 2),
        }
        for component, ss in components.items():
            rows.append({"expert": expert, "component": component, "variance_fraction": ss / ss_total, "sum_squares": ss})
    pd.DataFrame(rows).to_csv(out / "routing_variance_decomposition.csv", index=False)

    # Deterministic example: select cells with diverse dominant experts.  This
    # avoids a visually uninformative block caused by selecting only on alpha
    # variance (which can still leave the same expert dominant everywhere).
    dominant = np.argmax(a, axis=1)  # N x T
    switch_rows = [
        {"axis": "Across endpoints per molecule", "n_dominant_experts": int(len(np.unique(row)))}
        for row in dominant
    ]
    switch_rows.extend(
        {"axis": "Across molecules per endpoint", "n_dominant_experts": int(len(np.unique(column)))}
        for column in dominant.T
    )
    pd.DataFrame(switch_rows).to_csv(out / "routing_switch_summary.csv", index=False)

    ep_diversity = np.asarray([len(np.unique(x)) for x in dominant.T])
    ep_balance = np.asarray([
        -(lambda p: np.sum(p[p > 0] * np.log(p[p > 0])))(
            np.bincount(x, minlength=a.shape[1]) / len(x)
        ) for x in dominant.T
    ])
    ti = np.lexsort((ep_balance, ep_diversity))[-30:]
    mol_diversity = np.asarray([len(np.unique(x[ti])) for x in dominant])
    mol_balance = np.asarray([
        -(lambda p: np.sum(p[p > 0] * np.log(p[p > 0])))(
            np.bincount(x[ti], minlength=a.shape[1]) / len(ti)
        ) for x in dominant
    ])
    mi = np.lexsort((mol_balance, mol_diversity))[-24:]
    np.savez_compressed(out / "routing_heatmap_selection.npz", alpha=a[np.ix_(mi, np.arange(a.shape[1]), ti)], mol_id=mol_ids[mi], endpoint=endpoints[ti], expert=experts, molecule_index=mi, endpoint_index=ti)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ComponentDiscovery("src").discover_all()
    manifest = json.loads(args.manifest.read_text())
    seeds = sorted(int(s) for s in manifest["run_dirs"])
    for seed in seeds:
        export_seed(ROOT / manifest["run_dirs"][str(seed)], seed, args.out, args.batch_size)

    test = pd.concat([pd.read_parquet(args.out / f"heldout_labelled_pairs_seed{s}.parquet") for s in seeds], ignore_index=True)
    test = test[test["split"] == "test"].copy()
    corr, quant, coverage, annotated = score_statistics(test)
    corr.to_csv(args.out / "reliability_entropy_correlations.csv", index=False)
    quant.to_csv(args.out / "reliability_entropy_quintiles.csv", index=False)
    coverage.to_csv(args.out / "risk_coverage.csv", index=False)
    annotated.to_parquet(args.out / "test_labelled_pairs_annotated.parquet", index=False)
    endpoint_level_correlations(annotated).to_csv(
        args.out / "endpoint_level_score_correlations.csv", index=False
    )
    variance_decomposition(args.out, seeds)
    (args.out / "export_manifest.json").write_text(json.dumps({
        "source_manifest": str(args.manifest.relative_to(ROOT)), "seeds": seeds,
        "checkpoint": "checkpoints/model.pt", "splits": ["valid", "test"],
        "native_granularity": {"alpha": "molecule-expert-endpoint", "expert_prediction": "molecule-expert-endpoint", "uncertainty": "molecule-expert-endpoint", "learned_reliability": "molecule-expert"},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
