"""CLI for comparing all five LLM backends."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.evaluator import Evaluator
from evaluation.metrics import DEFAULT_BASELINES

BACKENDS = ["llama_3_1_8b", "llama_3_3_70b", "gpt_oss_20b", "qwen3_32b", "gpt_oss_120b"]

# Per-dataset baseline normalizers (mirrors evaluate.py and the yaml configs).
# Ensures every LLM backend is scored against the same fixed-cycle denominator
# so the comparison table reflects real improvement rather than self-normalised noise.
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

    parser = argparse.ArgumentParser(description="Compare PredGAT-CityGAT LLM backends")
    parser.add_argument(
        "--env",
        required=True,
        choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"],
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--backends", default="all")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--output", default="results/llm_comparison/")
    parser.add_argument("--baseline-ql", type=float, default=None,
                        help="Queue-length baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-delay", type=float, default=None,
                        help="Delay baseline for composite score (overrides dataset default).")
    parser.add_argument("--baseline-throughput", type=float, default=None,
                        help="Throughput baseline for composite score (overrides dataset default).")
    return parser.parse_args()


def main() -> None:
    """Run backend comparison."""

    args = parse_args()
    output = Path(args.output)
    run_id = f"llm_comparison_{args.env}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_dir = output / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    backend_ids = BACKENDS if args.backends == "all" else [item.strip() for item in args.backends.split(",")]

    # Use per-dataset baselines so all backends are compared on the same scale.
    baselines = dict(DATASET_BASELINES.get(args.env, DEFAULT_BASELINES))
    if args.baseline_ql is not None:
        baselines["QL"] = args.baseline_ql
    if args.baseline_delay is not None:
        baselines["Delay"] = args.baseline_delay
    if args.baseline_throughput is not None:
        baselines["Throughput"] = args.baseline_throughput
    flags = {"baseline_normalizers": baselines}

    table = {"run_id": run_id, "run_dir": str(run_dir), "env": args.env, "backends": {}}
    for backend in backend_ids:
        evaluator = Evaluator(
            args.checkpoint,
            args.env,
            backend,
            args.n_eval_episodes,
            str(run_dir),
            flags=dict(flags),  # copy per-backend so flags are independent
        )
        evaluator.run_dir = run_dir / backend
        result = evaluator.run()
        table["backends"][backend] = {
            "composite": result.get("composite"),
            "QL": result.get("QL"),
            "Delay": result.get("Delay"),
            "Throughput": result.get("Throughput"),
            "override_rate": result.get("override_rate"),
            "llm_call_count": result.get("llm_call_count"),
            "llm_latency_mean_ms": result.get("llm_latency_mean_ms"),
            "full": result,
        }

    with open(run_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)

    # Print a quick comparison table to stdout.
    print(f"\n{'Backend':<25} {'Composite':>10} {'QL':>8} {'Delay':>8} {'Throughput':>12} {'LLM calls':>10}")
    print("-" * 80)
    for backend, data in table["backends"].items():
        print(
            f"{backend:<25} {data['composite']:>10.2f} {(data['QL'] or 0):>8.2f} "
            f"{(data['Delay'] or 0):>8.2f} {(data['Throughput'] or 0):>12.2f} "
            f"{(data['llm_call_count'] or 0):>10}"
        )
    print()


if __name__ == "__main__":
    main()
