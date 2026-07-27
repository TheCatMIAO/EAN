"""Audit released expert OOF files for seed distinctness.

The audit detects evidence files with effectively identical predictions across
nominally different seeds. Such files do not provide independent repeated
runs and should be regenerated before reporting multi-seed results.

Usage:
    python scripts/arbitration/audit_oof_seeds.py             # audit everything
    python scripts/arbitration/audit_oof_seeds.py --dataset hiv
    python scripts/arbitration/audit_oof_seeds.py --strict    # exit 1 on any bug

The strict mode is intended for CI: any (dataset, expert) pair whose
mean-absolute-diff between seed-42 and seed-1337 predictions is below 1e-6
flags the OOFs as effectively single-seed and exits non-zero.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = REPO_ROOT / "evidence"

DATASETS = [
    "bbbp", "bace", "hiv",
    "tox21", "toxcast", "sider", "clintox", "muv",
    "esol", "freesolv", "lipophilicity",
]
EXPERTS = ["chemberta", "afp", "unimol", "pdv_rf"]
SEEDS = [42, 1337, 2024]


def audit_pair(ds: str, expert: str) -> tuple[str, float | None, float | None]:
    """Return (status, |s42-s1337|, |s42-s2024|).

    status ∈ {"OK", "IDENTICAL", "MISSING"}.
    """
    paths = {sd: EVIDENCE / ds / f"{expert}_seed{sd}.npz" for sd in SEEDS}
    if not all(p.exists() for p in paths.values()):
        return ("MISSING", None, None)
    preds = {sd: np.load(paths[sd], allow_pickle=True)["pred"] for sd in SEEDS}
    diff_42_1337 = float(np.abs(preds[42] - preds[1337]).mean())
    diff_42_2024 = float(np.abs(preds[42] - preds[2024]).mean())
    if diff_42_1337 < 1e-6 or diff_42_2024 < 1e-6:
        return ("IDENTICAL", diff_42_1337, diff_42_2024)
    return ("OK", diff_42_1337, diff_42_2024)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None,
                   help="Audit only this dataset (else all 11)")
    p.add_argument("--strict", action="store_true",
                   help="Exit code 1 if identical predictions are found")
    args = p.parse_args(argv)

    datasets = [args.dataset] if args.dataset else DATASETS
    bug_count = 0

    print(f"{'Dataset':<14}{'chemberta':<12}{'afp':<12}"
          f"{'unimol':<12}{'pdv_rf':<12}")
    print("=" * 62)
    for ds in datasets:
        row = [f"  {ds:<12}"]
        for exp in EXPERTS:
            status, d1, d2 = audit_pair(ds, exp)
            if status == "IDENTICAL":
                row.append(f"{'IDENTICAL':<12}")
                bug_count += 1
            elif status == "MISSING":
                row.append(f"{'MISSING':<12}")
            else:
                row.append(f"{'OK':<12}")
        print("".join(row))

    if bug_count:
        print(
            f"\nFound {bug_count} expert-dataset pair(s) with effectively "
            "identical predictions across seeds. Regenerate these OOF files "
            "before computing multi-seed summaries."
        )
        if args.strict:
            return 1
    else:
        print(
            f"\nAll {len(datasets)} audited dataset(s) use seed-distinct OOF "
            "predictions across the released experts."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
