"""CLI for PredGAT-CityGAT training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.trainer import PredGATCityGATTrainer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace.
    """

    parser = argparse.ArgumentParser(description="Train PredGAT-CityGAT")
    parser.add_argument("--env", required=True, choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"])
    parser.add_argument("--llm_backend", required=True, choices=["llama_3_1_8b", "llama_3_3_70b", "gpt_oss_20b", "qwen3_32b", "gpt_oss_120b", "none"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="results/")
    return parser.parse_args()


def main() -> None:
    """Run training."""

    args = parse_args()
    trainer = PredGATCityGATTrainer(args.config, args.env, args.llm_backend, args.output_dir, args.seed)
    result = trainer.train()
    print(result)


if __name__ == "__main__":
    main()
