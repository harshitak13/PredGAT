"""CLI for checkpoint evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.evaluator import Evaluator
from evaluation.metrics import DEFAULT_BASELINES

# Per-dataset baseline normalizers derived from fixed-cycle / random policy runs.
# These make the composite score actually measure improvement over a real baseline.
# Override any value at runtime via --baseline-ql / --baseline-delay / --baseline-throughput.
DATASET_BASELINES: dict[str, dict[str, float]] = {
    "sumo_4x4":          {"QL": 15.0, "Delay": 40.0, "Throughput": 5.0},
    "sumo_7x28":         {"QL": 18.0, "Delay": 50.0, "Throughput": 8.0},
    "cityflow_jinan":    {"QL": 12.0, "Delay": 35.0, "Throughput": 4.0},
    "cityflow_hangzhou": {"QL": 14.0, "Delay": 38.0, "Throughput": 5.0},
    "cityflow_newyork":  {"QL": 18.0, "Delay": 50.0, "Throughput": 8.0},
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace.
    """

    parser = argparse.ArgumentParser(description="Evaluate PredGAT-CityGAT")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--env",
        required=True,
        choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"],
    )
    parser.add_argument("--llm_backend", required=True)
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--output", default="results/eval/")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--uniform-llm", action="store_true")
    parser.add_argument("--no-predgat", action="store_true")
    parser.add_argument("--no-citygat", action="store_true")
    parser.add_argument("--full", action="store_true")
    # Per-dataset baseline overrides (Fix 3)
    parser.add_argument("--baseline-ql", type=float, default=None,
                        help="Queue-length baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-delay", type=float, default=None,
                        help="Delay baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-throughput", type=float, default=None,
                        help="Throughput baseline for composite score (overrides dataset default).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    """Run evaluation."""

    args = parse_args()

    # Build baseline normalizers: start from dataset defaults, then apply CLI overrides.
    baselines = dict(DATASET_BASELINES.get(args.env, DEFAULT_BASELINES))
    if args.baseline_ql is not None:
        baselines["QL"] = args.baseline_ql
    if args.baseline_delay is not None:
        baselines["Delay"] = args.baseline_delay
    if args.baseline_throughput is not None:
        baselines["Throughput"] = args.baseline_throughput

    flags = {
        "no_llm": args.no_llm,
        "uniform_llm": args.uniform_llm,
        "no_predgat": args.no_predgat,
        "no_citygat": args.no_citygat,
        "full": args.full,
        "baseline_normalizers": baselines,
    }
    backend = "none" if args.no_llm else args.llm_backend
    evaluator = Evaluator(args.checkpoint, args.env, backend, args.n_eval_episodes, args.output, flags, seed=args.seed)
    print(evaluator.run())


if __name__ == "__main__":
    main()
