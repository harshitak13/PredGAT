"""Statistical significance tests for PredGAT publication results.

Collects multi-seed evaluation metrics and performs paired tests comparing the
full system (V5) against the GAT-DQN-only baseline (V1).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def collect_eval_samples(results_root: Path, env_name: str, min_episodes: int) -> dict[str, dict[tuple[Any, ...], dict[str, Any]]]:
    """Collect newest paired V1/V5 samples from evaluation runs.

    Samples are keyed by ``(checkpoint_run, eval_seed)``. If multiple metrics
    files exist for the same key, the newest file wins. This prevents old smoke
    tests from being mixed into publication statistics.
    """

    variants: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {"V1": {}, "V5": {}}
    eval_runs = results_root / "eval" / "runs"
    if not eval_runs.exists():
        return variants

    for run_dir in eval_runs.iterdir():
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists() or env_name not in run_dir.name:
            continue
        with open(metrics_file, encoding="utf-8") as f:
            data = json.load(f)

        if int(data.get("episodes", 0)) < min_episodes:
            continue

        run_id = str(data.get("run_id", run_dir.name))
        flags = data.get("flags", {})
        variant_name = str(data.get("variant", ""))
        llm_backend = str(data.get("llm_backend", ""))
        if (
            variant_name.startswith("V1")
            or "_none_" in run_id
            or (
                bool(flags.get("no_llm", False))
                and bool(flags.get("no_predgat", False))
                and bool(flags.get("no_citygat", False))
            )
        ):
            variant = "V1"
        elif variant_name.startswith("V5") or (llm_backend and llm_backend != "none"):
            variant = "V5"
        else:
            continue

        checkpoint_run = str(data.get("checkpoint_run") or data.get("checkpoint") or run_id)
        seed = int(data.get("seed", 42))
        sample = {
            "QL": float(data.get("QL", 0.0)),
            "Delay": float(data.get("Delay", 0.0)),
            "Throughput": float(data.get("Throughput", 0.0)),
            "composite": float(data.get("composite", 0.0)),
            "seed": seed,
            "llm_backend": llm_backend,
            "run_id": run_id,
            "checkpoint_run": checkpoint_run,
            "mtime": metrics_file.stat().st_mtime,
        }
        key = (checkpoint_run, seed) if variant == "V1" else (checkpoint_run, seed, llm_backend)
        previous = variants[variant].get(key)
        if previous is None or sample["mtime"] > previous["mtime"]:
            variants[variant][key] = sample

    return variants


def paired_tests(v1_values: list[float], v5_values: list[float], metric_name: str) -> dict[str, Any]:
    """Run paired t-test and Wilcoxon signed-rank test."""

    from scipy import stats  # type: ignore

    v1 = np.array(v1_values, dtype=np.float64)
    v5 = np.array(v5_values, dtype=np.float64)
    n = min(len(v1), len(v5))
    if n < 2:
        return {"metric": metric_name, "n_pairs": n, "error": "Not enough paired samples (need >= 2)."}

    v1 = v1[:n]
    v5 = v5[:n]
    diff = v5 - v1

    if np.allclose(diff, 0.0):
        t_stat, t_pvalue = float("nan"), 1.0
    else:
        t_stat, t_pvalue = stats.ttest_rel(v5, v1)

    try:
        w_stat, w_pvalue = stats.wilcoxon(diff, alternative="two-sided")
    except ValueError:
        w_stat, w_pvalue = float("nan"), float("nan")

    d_mean = float(np.mean(diff))
    d_std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohens_d = d_mean / d_std if d_std > 1e-9 else None
    v1_mean = float(np.mean(v1))
    v5_mean = float(np.mean(v5))

    return {
        "metric": metric_name,
        "n_pairs": n,
        "v1_mean": v1_mean,
        "v1_std": float(np.std(v1, ddof=1)) if n > 1 else 0.0,
        "v5_mean": v5_mean,
        "v5_std": float(np.std(v5, ddof=1)) if n > 1 else 0.0,
        "improvement_abs": v5_mean - v1_mean,
        "improvement_pct": 100.0 * (v5_mean - v1_mean) / max(abs(v1_mean), 1e-9),
        "cohens_d": cohens_d,
        "paired_ttest": {
            "t_statistic": None if math.isnan(float(t_stat)) else float(t_stat),
            "p_value": float(t_pvalue),
            "significant_005": bool(t_pvalue < 0.05),
            "significant_001": bool(t_pvalue < 0.01),
        },
        "wilcoxon": {
            "w_statistic": None if math.isnan(float(w_stat)) else float(w_stat),
            "p_value": None if math.isnan(float(w_pvalue)) else float(w_pvalue),
            "significant_005": bool(w_pvalue < 0.05) if not math.isnan(float(w_pvalue)) else None,
            "significant_001": bool(w_pvalue < 0.01) if not math.isnan(float(w_pvalue)) else None,
            "note": "Wilcoxon requires >= 6 samples for reliability" if n < 6 else None,
        },
    }


def generate_summary_table(results_by_backend: dict[str, list[dict[str, Any]]], env_name: str, pairs_by_backend: dict[str, int]) -> str:
    """Generate a markdown table summarizing statistical tests."""

    lines = [
        f"# Statistical Significance - {env_name}",
        "",
        "| Backend | Pairs | Metric | V1 (mean+/-std) | V5 (mean+/-std) | Delta (%) | Cohen's d | t-test p | Wilcoxon p | Sig.? |",
        "|---------|-------|--------|------------------|------------------|-----------|-----------|----------|------------|-------|",
    ]
    for backend, results in results_by_backend.items():
        for r in results:
            if "error" in r:
                lines.append(f"| {backend} | {pairs_by_backend.get(backend, 0)} | {r['metric']} | N/A | N/A | N/A | N/A | N/A | N/A | {r['error']} |")
                continue
            v1_str = f"{r['v1_mean']:.4f}+/-{r['v1_std']:.4f}"
            v5_str = f"{r['v5_mean']:.4f}+/-{r['v5_std']:.4f}"
            imp_str = f"{r['improvement_pct']:+.1f}%"
            d_str = f"{r['cohens_d']:.3f}" if r["cohens_d"] is not None else "N/A"
            tp = r["paired_ttest"]["p_value"]
            tp_str = f"{tp:.4f}" if tp >= 0.001 else f"{tp:.2e}"
            wp = r["wilcoxon"]["p_value"]
            wp_str = f"{wp:.4f}" if wp is not None and wp >= 0.001 else (f"{wp:.2e}" if wp is not None else "N/A")
            sig = "yes p<0.01" if r["paired_ttest"]["significant_001"] else ("yes p<0.05" if r["paired_ttest"]["significant_005"] else "no")
            lines.append(
                f"| {backend} | {pairs_by_backend.get(backend, 0)} | {r['metric']} | {v1_str} | {v5_str} | "
                f"{imp_str} | {d_str} | {tp_str} | {wp_str} | {sig} |"
            )
    lines.append("")
    lines.append("> Significance is based on paired t-test p-values; inspect Wilcoxon for small samples.")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical significance tests for PredGAT")
    parser.add_argument(
        "--env",
        required=True,
        choices=["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"],
    )
    parser.add_argument("--results-dir", default="results/", help="Root results directory.")
    parser.add_argument("--output", default="results/stats/", help="Output directory.")
    parser.add_argument("--min-episodes", type=int, default=10, help="Ignore eval runs with fewer episodes.")
    parser.add_argument("--llm-backend", default="all", help="LLM backend to analyze, or 'all'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = ROOT / args.results_dir
    output_dir = ROOT / args.output / args.env
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Collecting evaluation data for {args.env}...", flush=True)
    variants = collect_eval_samples(results_root, args.env, args.min_episodes)
    available_backends = sorted({str(key[2]) for key in variants["V5"] if len(key) == 3 and key[2]})
    backends = available_backends if args.llm_backend == "all" else [args.llm_backend]
    print(
        f"  Found {len(variants['V1'])} V1 samples, {len(variants['V5'])} V5 samples, "
        f"backends={', '.join(available_backends) if available_backends else 'none'}",
        flush=True,
    )

    if not backends:
        print("\n[Warning] Not enough paired data for statistical tests.", flush=True)
        print("  Run the publication workflow with matching V1/V5 evaluations.", flush=True)
        return

    metrics_to_test = ["QL", "Delay", "Throughput", "composite"]
    all_results: dict[str, list[dict[str, Any]]] = {}
    pairs_by_backend: dict[str, int] = {}
    for backend in backends:
        v1_keys = set(variants["V1"])
        paired_keys = sorted(key for key in v1_keys if (*key, backend) in variants["V5"])
        pairs_by_backend[backend] = len(paired_keys)
        print(f"  {backend}: {len(paired_keys)} paired samples", flush=True)
        if len(paired_keys) < 2:
            all_results[backend] = [
                {"metric": metric, "n_pairs": len(paired_keys), "error": "Not enough paired samples (need >= 2)."}
                for metric in metrics_to_test
            ]
            continue

        backend_results = []
        for metric in metrics_to_test:
            v1_vals = [variants["V1"][key][metric] for key in paired_keys]
            v5_vals = [variants["V5"][(*key, backend)][metric] for key in paired_keys]
            result = paired_tests(v1_vals, v5_vals, metric)
            backend_results.append(result)
            if "error" not in result:
                sig_str = "yes" if result["paired_ttest"]["significant_005"] else "no"
                print(
                    f"    {metric}: V1={result['v1_mean']:.4f} -> V5={result['v5_mean']:.4f} "
                    f"(delta={result['improvement_pct']:+.1f}%, p={result['paired_ttest']['p_value']:.4f}) {sig_str}",
                    flush=True,
                )
        all_results[backend] = backend_results

    sig_path = output_dir / "significance.json"
    with open(sig_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults written to {sig_path}", flush=True)

    table = generate_summary_table(all_results, args.env, pairs_by_backend)
    table_path = output_dir / "summary_table.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table)
    print(f"Table written to {table_path}", flush=True)


if __name__ == "__main__":
    main()
