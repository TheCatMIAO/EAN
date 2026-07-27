"""Run one config through the maintained main experiment pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import run_experiment


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Run one molecular property prediction configuration'
    )
    parser.add_argument('--config', type=str, required=True, help='Path to configuration YAML file')
    parser.add_argument('--output-dir', type=str, default=None, help='Optional output directory override')
    parser.add_argument('--gpu', type=int, default=None, help='Optional GPU id override, e.g. 0 -> cuda:0')
    args = parser.parse_args()

    config = load_config(args.config)

    if args.output_dir:
        config['output_dir'] = args.output_dir
    if args.gpu is not None:
        config.setdefault('trainer', {})['device'] = f'cuda:{args.gpu}'

    run_experiment(config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
