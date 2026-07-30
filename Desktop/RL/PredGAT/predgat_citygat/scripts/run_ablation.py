"""CLI for ablation studies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ablation.ablation_runner import AblationRunner


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace.
    """

    parser = argparse.ArgumentParser(description="Run PredGAT-CityGAT ablations")
    parser.add_argument("--env", required=True, choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"])
    parser.add_argument("--variants", default="all")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--output", default="results/ablation/")
    parser.add_argument("--llm_backend", default="none")
    parser.add_argument("--baseline-ql", type=float, default=None,
                        help="Queue-length baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-delay", type=float, default=None,
                        help="Delay baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-throughput", type=float, default=None,
                        help="Throughput baseline for composite score (overrides dataset default).")
    return parser.parse_args()


def main() -> None:
    """Run ablation study."""

    args = parse_args()
    baselines = {}
    if args.baseline_ql is not None:
        baselines["QL"] = args.baseline_ql
    if args.baseline_delay is not None:
        baselines["Delay"] = args.baseline_delay
    if args.baseline_throughput is not None:
        baselines["Throughput"] = args.baseline_throughput

    runner = AblationRunner(
        args.env,
        args.variants,
        args.n_eval_episodes,
        args.output,
        args.llm_backend,
        baseline_normalizers=baselines if baselines else None
    )
    print(runner.run())


if __name__ == "__main__":
    main()
