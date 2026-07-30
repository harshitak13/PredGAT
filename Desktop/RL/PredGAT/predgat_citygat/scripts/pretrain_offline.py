"""CLI for offline pretraining from real transition data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.offline_pretrainer import OfflinePretrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline pretrain PredGAT-CityGAT")
    parser.add_argument("--env", required=True, choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default="")
    parser.add_argument("--collect_steps", type=int, default=0)
    parser.add_argument("--behavior_policy", choices=["fixed_time", "random", "current"], default="fixed_time")
    parser.add_argument("--save_dataset", default="")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="results/offline_pretrain/")
    parser.add_argument("--variant", default="V5_PredGAT_CityGAT_full")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pretrainer = OfflinePretrainer(args.config, args.env, args.output_dir, args.seed, args.variant)
    if args.dataset:
        pretrainer.load_dataset(args.dataset)
    if args.collect_steps > 0:
        pretrainer.collect_dataset(args.collect_steps, args.behavior_policy, args.save_dataset or None)
    print(pretrainer.pretrain(args.updates))


if __name__ == "__main__":
    main()
