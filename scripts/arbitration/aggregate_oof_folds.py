"""Aggregate fold-parallel OOF partials into the canonical OOF npz.

Given:
  evidence/{ds}/{expert}_seed{sd}_fold{0}.npz  (k partials, one per fold)
  evidence/{ds}/{expert}_seed{sd}_fold{1}.npz
  ...
  evidence/{ds}/{expert}_seed{sd}_fold{k-1}.npz
  evidence/{ds}/{expert}_seed{sd}_final.npz    (valid+test from full-train fit)

Produces:
  evidence/{ds}/{expert}_seed{sd}.npz  (canonical format consumed by EvidenceFeaturizer)

Usage:
  python scripts/arbitration/aggregate_oof_folds.py \\
      --dataset tox21 --expert unimol --seed 42 --k 5

Also re-loads the dataset to get the canonical train mol_id order, since the
fold partials only store per-fold held-out mol_ids.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.component_discovery import ComponentDiscovery
from src.core.registry import DATASETS


def _source_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "meta" not in data.files:
            raise RuntimeError(f"{path} missing meta")
        try:
            meta = json.loads(str(data["meta"].item()))
        except Exception as exc:
            raise RuntimeError(f"{path} has invalid meta JSON") from exc
    if not isinstance(meta, dict):
        raise RuntimeError(f"{path} meta must decode to an object")
    return meta


def aggregate(dataset: str, expert: str, seed: int, k: int = 5, evidence_dir: str = "evidence"):
    ComponentDiscovery("src").discover_all()
    loader = DATASETS.build({"type": "OGBMolBenchmark",
                              "params": {"name": dataset}})
    mol_dataset = loader.load()
    records = mol_dataset.records
    canonical_name = getattr(loader, "short_name", dataset)

    # Re-derive split_tag from the records' split metadata (matches collect_oof)
    train_records = [r for r in records if r.metadata.get("split_tag") == "train"]
    valid_records = [r for r in records if r.metadata.get("split_tag") == "valid"]
    test_records = [r for r in records if r.metadata.get("split_tag") == "test"]

    train_ids = [r.mol_id for r in train_records]
    train_id_to_idx = {mid: i for i, mid in enumerate(train_ids)}

    # Load fold partials, stitch train predictions
    fold_paths = [Path(evidence_dir) / canonical_name / f"{expert}_seed{seed}_fold{i}.npz" for i in range(k)]
    missing = [p for p in fold_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing fold partials: {missing}")
    final_path = Path(evidence_dir) / canonical_name / f"{expert}_seed{seed}_final.npz"
    if not final_path.exists():
        raise FileNotFoundError(f"Missing final partial: {final_path}")

    source_paths = fold_paths + [final_path]
    source_meta = [_source_meta(path) for path in source_paths]
    policy_fields = (
        "missing_label_policy",
        "loss_name",
        "internal_validation_policy",
        "internal_validation_fraction",
        "protocol_code_sha256",
    )
    agreed_policy = {
        field: source_meta[0].get(field)
        for field in policy_fields
    }
    disagreements = []
    for path, meta in zip(source_paths[1:], source_meta[1:]):
        for field, expected in agreed_policy.items():
            if meta.get(field) != expected:
                disagreements.append(
                    f"{path.name}:{field}={meta.get(field)!r} (expected {expected!r})"
                )
    if disagreements:
        raise RuntimeError(
            "Fold/final policy metadata disagree: " + "; ".join(disagreements)
        )
    seed_disagreements = [
        f"{path.name}:internal_validation_seed={meta.get('internal_validation_seed')!r} "
        f"(expected effective_model_seed={meta.get('effective_model_seed')!r})"
        for path, meta in zip(source_paths, source_meta)
        if meta.get("internal_validation_seed") != meta.get("effective_model_seed")
    ]
    if seed_disagreements:
        raise RuntimeError(
            "Source internal-validation seeds are not bound to model seeds: "
            + "; ".join(seed_disagreements)
        )

    # Determine n_tasks from first fold
    with np.load(fold_paths[0], allow_pickle=True) as d0:
        pred0 = np.asarray(d0['pred'], dtype=np.float32)
    n_tasks = pred0.shape[1] if pred0.ndim == 2 else 1

    oof_pred = np.full((len(train_records), n_tasks), np.nan, dtype=np.float32)
    oof_unc = np.full((len(train_records), n_tasks), np.nan, dtype=np.float32)

    covered = 0
    seen_train_ids = set()
    for fp in fold_paths:
        with np.load(fp, allow_pickle=True) as d:
            mol_ids = d['mol_id'].astype(str)
            pred = np.asarray(d['pred'], dtype=np.float32)
            unc = np.asarray(d['uncertainty'], dtype=np.float32)
        if pred.ndim == 1: pred = pred.reshape(-1, 1)
        if unc.ndim == 1: unc = unc.reshape(-1, 1)
        for i, mid in enumerate(mol_ids):
            idx = train_id_to_idx.get(mid)
            if idx is None:
                raise RuntimeError(f"{fp} contains non-canonical train mol_id {mid!r}")
            if mid in seen_train_ids:
                raise RuntimeError(f"duplicate OOF mol_id across fold partials: {mid!r}")
            seen_train_ids.add(mid)
            oof_pred[idx] = pred[i]
            oof_unc[idx] = unc[i]
            covered += 1
    print(f"Train OOF coverage: {covered}/{len(train_records)} = {100*covered/len(train_records):.1f}%")
    if covered != len(train_records) or not np.isfinite(oof_pred).all() or not np.isfinite(oof_unc).all():
        raise RuntimeError(
            f"incomplete/non-finite train OOF coverage: {covered}/{len(train_records)}"
        )

    # Load final partial — valid + test predictions
    with np.load(final_path, allow_pickle=True) as fd:
        valid_mol_id_order = fd['valid_mol_id'].astype(str)
        test_mol_id_order = fd['test_mol_id'].astype(str)
        valid_pred = np.asarray(fd['valid_pred'], dtype=np.float32)
        valid_unc = np.asarray(fd['valid_unc'], dtype=np.float32)
        test_pred = np.asarray(fd['test_pred'], dtype=np.float32)
        test_unc = np.asarray(fd['test_unc'], dtype=np.float32)
    if valid_pred.ndim == 1: valid_pred = valid_pred.reshape(-1, 1)
    if valid_unc.ndim == 1: valid_unc = valid_unc.reshape(-1, 1)
    if test_pred.ndim == 1: test_pred = test_pred.reshape(-1, 1)
    if test_unc.ndim == 1: test_unc = test_unc.reshape(-1, 1)

    expected_valid_ids = np.asarray([r.mol_id for r in valid_records]).astype(str)
    expected_test_ids = np.asarray([r.mol_id for r in test_records]).astype(str)
    if not np.array_equal(valid_mol_id_order, expected_valid_ids):
        raise RuntimeError("final partial valid_mol_id does not match canonical record order")
    if not np.array_equal(test_mol_id_order, expected_test_ids):
        raise RuntimeError("final partial test_mol_id does not match canonical record order")

    # Re-align valid/test to records' order
    v_lookup = {mid: i for i, mid in enumerate(valid_mol_id_order)}
    t_lookup = {mid: i for i, mid in enumerate(test_mol_id_order)}
    valid_pred_aligned = np.full((len(valid_records), n_tasks), np.nan, dtype=np.float32)
    valid_unc_aligned = np.full((len(valid_records), n_tasks), np.nan, dtype=np.float32)
    test_pred_aligned = np.full((len(test_records), n_tasks), np.nan, dtype=np.float32)
    test_unc_aligned = np.full((len(test_records), n_tasks), np.nan, dtype=np.float32)
    for i, r in enumerate(valid_records):
        j = v_lookup.get(r.mol_id)
        if j is not None:
            valid_pred_aligned[i] = valid_pred[j]
            valid_unc_aligned[i] = valid_unc[j]
    for i, r in enumerate(test_records):
        j = t_lookup.get(r.mol_id)
        if j is not None:
            test_pred_aligned[i] = test_pred[j]
            test_unc_aligned[i] = test_unc[j]

    # Assemble canonical npz
    all_split_tags = (
        ["train"] * len(train_records)
        + ["valid"] * len(valid_records)
        + ["test"] * len(test_records)
    )
    all_ids = train_ids + [r.mol_id for r in valid_records] + [r.mol_id for r in test_records]
    all_pred = np.concatenate([oof_pred, valid_pred_aligned, test_pred_aligned], axis=0)
    all_unc = np.concatenate([oof_unc, valid_unc_aligned, test_unc_aligned], axis=0)

    out_path = Path(evidence_dir) / canonical_name / f"{expert}_seed{seed}.npz"
    np.savez(
        out_path,
        split_tag=np.array(all_split_tags),
        mol_id=np.array(all_ids),
        pred=all_pred,
        uncertainty=all_unc,
        meta=json.dumps({
            "dataset": dataset, "expert": expert, "seed": seed,
            "k": k, "task_type": source_meta[0].get("task_type"),
            "n_tasks": n_tasks, "aggregated_from": "fold-parallel",
            "missing_label_policy": agreed_policy["missing_label_policy"],
            "loss_name": agreed_policy["loss_name"],
            "internal_validation_policy": agreed_policy["internal_validation_policy"],
            "internal_validation_fraction": agreed_policy["internal_validation_fraction"],
            "internal_validation_seed_policy": "effective_model_seed_per_source",
            "protocol_code_sha256": agreed_policy["protocol_code_sha256"],
        }),
    )
    print(f"Aggregated → {out_path}  (pred shape {all_pred.shape})")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--expert", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--evidence-dir", default="evidence")
    args = parser.parse_args()
    aggregate(args.dataset, args.expert, args.seed, args.k, args.evidence_dir)


if __name__ == "__main__":
    main()
