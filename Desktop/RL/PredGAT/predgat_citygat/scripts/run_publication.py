"""Publication workflow runner for PredGAT-CityGAT."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "sumo_4x4": "configs/sumo_4x4.yaml",
    "sumo_7x28": "configs/sumo_7x28.yaml",
    "cityflow_jinan": "configs/cityflow_jinan.yaml",
    "cityflow_hangzhou": "configs/cityflow_hangzhou.yaml",
    "cityflow_newyork": "configs/cityflow_newyork.yaml",
}

SUITES = {
    "sumo": ["sumo_4x4", "sumo_7x28"],
    "cityflow": ["cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"],
    "all": ["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"],
}

LLM_BACKENDS = ["llama_3_1_8b", "llama_3_3_70b", "gpt_oss_20b", "qwen3_32b", "gpt_oss_120b"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Run publication-ready PredGAT-CityGAT experiments")
    parser.add_argument("--suite", choices=sorted(SUITES), default="all", help="Network suite to run.")
    parser.add_argument("--env", choices=sorted(CONFIGS), action="append", help="Specific env to run; may be repeated.")
    parser.add_argument("--seeds", default="42, 43,44", help="Comma-separated training seeds.")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--output_dir", default="results/")
    parser.add_argument("--reuse_checkpoints", action="store_true", help="Skip training and reuse existing checkpoints.")
    parser.add_argument("--skip_ablation", action="store_true", help="Skip ablation suite.")
    parser.add_argument(
        "--llm_backend",
        default="all",
        help="LLM backend for V5 evaluations, or 'all' to run all publication backends.",
    )
    return parser.parse_args()


def run_command(args: list[str]) -> None:
    """Run a child command from the project root."""

    print("\n$ " + " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def parse_seeds(value: str) -> list[int]:
    """Parse comma-separated seed values."""

    return [int(item.strip()) for item in value.split(",") if item.strip()]


def selected_llm_backends(value: str) -> list[str]:
    """Return the LLM backend list requested by the CLI."""

    if value.strip().lower() == "all":
        return LLM_BACKENDS
    backends = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(backends) - set(LLM_BACKENDS))
    if unknown:
        raise ValueError(f"Unknown LLM backend(s): {', '.join(unknown)}")
    return backends


def final_checkpoint(run_dir: Path) -> Path | None:
    """Return the newest checkpoint in a run directory."""

    checkpoints = sorted((run_dir / "checkpoints").glob("*.pt"), key=lambda path: path.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None


def newest_checkpoint(env_name: str, output_dir: str = "results/") -> Path:
    """Return the newest final checkpoint for an environment."""

    runs_root = (ROOT / output_dir).resolve() / "runs"
    run_dirs = sorted(runs_root.glob(f"{env_name}_none_*"), key=lambda path: path.stat().st_mtime, reverse=True)
    for run_dir in run_dirs:
        checkpoint = final_checkpoint(run_dir)
        if checkpoint is not None:
            return checkpoint
    raise FileNotFoundError(f"No checkpoint found for {env_name}. Run training first.")


def existing_final_checkpoints(env_name: str, output_dir: str = "results/") -> list[Path]:
    """Return one final checkpoint from each existing non-LLM run."""

    runs_root = (ROOT / output_dir).resolve() / "runs"
    checkpoints = []
    for run_dir in sorted(runs_root.glob(f"{env_name}_none_*")):
        checkpoint = final_checkpoint(run_dir)
        if checkpoint is not None:
            checkpoints.append(checkpoint)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found for {env_name}. Run without --reuse_checkpoints first.")
    return checkpoints


def train_env(env_name: str, seeds: list[int], output_dir: str) -> list[Path]:
    """Train all seeds and return the final checkpoint for each new run."""

    checkpoints = []
    for seed in seeds:
        run_command(
            [
                sys.executable,
                "scripts/train.py",
                "--env",
                env_name,
                "--llm_backend",
                "none",
                "--config",
                CONFIGS[env_name],
                "--seed",
                str(seed),
                "--output_dir",
                output_dir,
            ]
        )
        checkpoints.append(newest_checkpoint(env_name, output_dir))
    return checkpoints


def run_baselines(env_name: str, seeds: list[int], episodes: int) -> dict[str, float] | None:
    """Run fixed-cycle and actuated baselines to measure real normalizers."""

    print(f"\n--- Running Baselines for {env_name} ---", flush=True)
    seeds_str = ",".join(map(str, seeds))
    run_command(
        [
            sys.executable,
            "scripts/run_baselines.py",
            "--env",
            env_name,
            "--episodes",
            str(episodes),
            "--seeds",
            seeds_str,
        ]
    )
    baselines_path = ROOT / "results" / "baselines" / env_name / "baselines.json"
    if baselines_path.exists():
        with open(baselines_path, encoding="utf-8") as f:
            data = json.load(f)
            return data.get("recommended_baselines")
    return None


def evaluate_baseline(
    env_name: str, checkpoint: Path, episodes: int, seed: int = 42, baselines: dict[str, float] | None = None
) -> None:
    """Evaluate a checkpoint without LLM (V1 baseline)."""

    cmd = [
        sys.executable,
        "scripts/evaluate.py",
        "--checkpoint",
        str(checkpoint),
        "--env",
        env_name,
        "--llm_backend",
        "none",
        "--n_eval_episodes",
        str(episodes),
        "--output",
        "results/eval/",
        "--no-llm",
        "--no-predgat",
        "--no-citygat",
        "--seed",
        str(seed),
    ]
    if baselines:
        cmd.extend(
            [
                "--baseline-ql",
                str(baselines["QL"]),
                "--baseline-delay",
                str(baselines["Delay"]),
                "--baseline-throughput",
                str(baselines["Throughput"]),
            ]
        )
    run_command(cmd)


def evaluate_full(
    env_name: str,
    checkpoint: Path,
    episodes: int,
    llm_backend: str,
    seed: int = 42,
    baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint with LLM (V5 full system)."""

    cmd = [
        sys.executable,
        "scripts/evaluate.py",
        "--checkpoint",
        str(checkpoint),
        "--env",
        env_name,
        "--llm_backend",
        llm_backend,
        "--n_eval_episodes",
        str(episodes),
        "--output",
        "results/eval/",
        "--seed",
        str(seed),
    ]
    if baselines:
        cmd.extend(
            [
                "--baseline-ql",
                str(baselines["QL"]),
                "--baseline-delay",
                str(baselines["Delay"]),
                "--baseline-throughput",
                str(baselines["Throughput"]),
            ]
        )
    run_command(cmd)
    return newest_eval_metrics(env_name, llm_backend, checkpoint, seed)


def newest_eval_metrics(env_name: str, backend: str, checkpoint: Path, seed: int) -> dict[str, Any]:
    """Return the newest metrics file for a completed evaluation command."""

    eval_root = ROOT / "results" / "eval" / "runs"
    metrics_files = sorted(
        eval_root.glob(f"eval_{env_name}_{backend}_s{seed}_*/metrics.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    checkpoint_str = str(checkpoint)
    for metrics_file in metrics_files:
        with open(metrics_file, encoding="utf-8") as f:
            data = json.load(f)
        if str(data.get("checkpoint", "")) == checkpoint_str:
            return data
    if metrics_files:
        with open(metrics_files[0], encoding="utf-8") as f:
            return json.load(f)
    return {}


def compare_llms(env_name: str, checkpoint: Path, episodes: int, baselines: dict[str, float] | None = None) -> None:
    """Run all five LLM backends one by one and store comparison results."""

    print(f"Running LLM layer for {env_name} with: {', '.join(LLM_BACKENDS)}", flush=True)
    cmd = [
        sys.executable,
        "scripts/llm_comparison.py",
        "--env",
        env_name,
        "--checkpoint",
        str(checkpoint),
        "--backends",
        "all",
        "--n_eval_episodes",
        str(episodes),
        "--output",
        "results/llm_comparison/",
    ]
    if baselines:
        cmd.extend(
            [
                "--baseline-ql",
                str(baselines["QL"]),
                "--baseline-delay",
                str(baselines["Delay"]),
                "--baseline-throughput",
                str(baselines["Throughput"]),
            ]
        )
    run_command(cmd)


def write_llm_comparison_from_eval(
    env_name: str,
    checkpoint: Path,
    episodes: int,
    seed: int,
    backend_results: dict[str, dict[str, object]],
) -> None:
    """Write a comparison JSON/table from already completed V5 evaluations."""

    import time
    import uuid

    run_id = f"llm_comparison_{env_name}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_dir = ROOT / "results" / "llm_comparison" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    table = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "env": env_name,
        "checkpoint": str(checkpoint),
        "seed": seed,
        "episodes": episodes,
        "backends": backend_results,
    }
    with open(run_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)

    print(f"\nLLM comparison from V5 evals written to {run_dir / 'comparison.json'}", flush=True)


def run_ablation(env_name: str, episodes: int, llm_backend: str, baselines: dict[str, float] | None = None) -> None:
    """Run the ablation suite."""

    cmd = [
        sys.executable,
        "scripts/run_ablation.py",
        "--env",
        env_name,
        "--variants",
        "all",
        "--n_eval_episodes",
        str(episodes),
        "--llm_backend",
        llm_backend,
        "--output",
        "results/ablation/",
    ]
    if baselines:
        cmd.extend(
            [
                "--baseline-ql",
                str(baselines["QL"]),
                "--baseline-delay",
                str(baselines["Delay"]),
                "--baseline-throughput",
                str(baselines["Throughput"]),
            ]
        )
    run_command(cmd)


def run_statistical_analysis(env_name: str) -> None:
    """Run paired Wilcoxon signed-rank and t-tests comparing V5 vs V1."""

    print(f"\n--- Running Statistical Significance Analysis for {env_name} ---", flush=True)
    run_command([sys.executable, "scripts/statistical_analysis.py", "--env", env_name])


def main() -> None:
    """Run the selected publication workflow."""

    args = parse_args()
    envs = args.env if args.env else SUITES[args.suite]
    seeds = parse_seeds(args.seeds)
    llm_backends = selected_llm_backends(args.llm_backend)
    ablation_backend = llm_backends[0] if llm_backends else "none"

    for env_name in envs:
        print(f"\n=== {env_name} ===", flush=True)
        # 1. Run baselines to get true measured denominators for QL, Delay, Throughput
        baselines = run_baselines(env_name, seeds, args.n_eval_episodes)

        # 2. Train or retrieve checkpoints
        checkpoints = (
            existing_final_checkpoints(env_name, args.output_dir)
            if args.reuse_checkpoints
            else train_env(env_name, seeds, args.output_dir)
        )

        # 3. Evaluate each checkpoint on all seeds for both V1 and V5 configurations
        for checkpoint in checkpoints:
            print(f"Final checkpoint: {checkpoint}", flush=True)
            for seed in seeds:
                evaluate_baseline(env_name, checkpoint, args.n_eval_episodes, seed=seed, baselines=baselines)
                backend_results = {}
                for backend in llm_backends:
                    result = evaluate_full(
                        env_name,
                        checkpoint,
                        args.n_eval_episodes,
                        backend,
                        seed=seed,
                        baselines=baselines,
                    )
                    backend_results[backend] = {
                        "composite": result.get("composite"),
                        "QL": result.get("QL"),
                        "Delay": result.get("Delay"),
                        "Throughput": result.get("Throughput"),
                        "override_rate": result.get("override_rate"),
                        "llm_call_count": result.get("llm_call_count"),
                        "llm_latency_mean_ms": result.get("llm_latency_mean_ms"),
                        "run_id": result.get("run_id"),
                        "run_dir": result.get("run_dir"),
                    }
                if len(llm_backends) > 1:
                    write_llm_comparison_from_eval(env_name, checkpoint, args.n_eval_episodes, seed, backend_results)

        # 4. Run ablation suite if requested
        if not args.skip_ablation:
            run_ablation(env_name, args.n_eval_episodes, ablation_backend, baselines=baselines)

        # 5. Compute statistical significance tests between V5 and V1
        run_statistical_analysis(env_name)


if __name__ == "__main__":
    main()
