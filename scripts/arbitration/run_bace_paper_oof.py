#!/usr/bin/env python3
"""Generate one BACE expert evidence file with the reported OOF protocol."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.arbitration import collect_oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expert",
        required=True,
        choices=["chemberta", "afp", "unimol", "pdv_rf"],
    )
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=[42, 1337, 2024],
    )
    parser.add_argument(
        "--out-dir",
        default="evidence",
    )
    args = parser.parse_args()

    # The BACE evidence used a common batch size of 64 for neural experts.
    spec = dict(collect_oof.EXPERT_SPECS[args.expert])
    if "train" in spec:
        spec["train"] = dict(spec["train"])
        spec["train"]["batch_size"] = 64
    collect_oof.EXPERT_SPECS[args.expert] = spec

    kwargs = {
        "dataset": "bace",
        "expert": args.expert,
        "seed": args.seed,
        "k": 5,
        "out_dir": args.out_dir,
        "task_type": "classification",
    }
    if args.expert == "pdv_rf":
        kwargs["rf_n_estimators"] = 500
    if args.expert == "unimol":
        kwargs.update(
            {
                "unimol_batch_size": 64,
                "unimol_epochs": 40,
                "unimol_lr": 1.0e-4,
                "unimol_early_stopping": 5,
                "unimol_model_size": "84m",
            }
        )
    collect_oof.run_collect(**kwargs)


if __name__ == "__main__":
    main()
