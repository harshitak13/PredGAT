"""Measure fixed-cycle and actuated baselines on SUMO and CityFlow networks.

This script runs simulations under two non-RL controllers and records
the same metrics (QL, Delay, Throughput) used by PredGAT evaluation.
The measured values replace the hardcoded guesses in ``evaluate.py``
so that composite scores reflect real improvement.

Supports all five datasets:
  sumo_4x4, sumo_7x28, cityflow_jinan, cityflow_hangzhou, cityflow_newyork

Usage
-----
    python scripts/run_baselines.py --env sumo_4x4 --episodes 10 --seeds 42,43,44
    python scripts/run_baselines.py --env cityflow_jinan --episodes 10 --seeds 42,43,44
    python scripts/run_baselines.py --env all --episodes 10 --seeds 42,43,44

Output
------
    results/baselines/<env>/baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALL_ENVS = ["sumo_4x4", "sumo_7x28", "cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"]
SUMO_ENVS = {"sumo_4x4", "sumo_7x28"}
CITYFLOW_ENVS = {"cityflow_jinan", "cityflow_hangzhou", "cityflow_newyork"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _std(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------

class FixedCycleController:
    """Rotates through phases in fixed order, equal green time per phase."""

    def __init__(self, junction_ids: list[str], phase_counts: dict[str, int]) -> None:
        self.junction_ids = junction_ids
        self.phase_counts = phase_counts
        self._step = 0

    def act(self, observations: dict[str, np.ndarray] | None = None) -> dict[str, int]:
        actions = {}
        for jid in self.junction_ids:
            n_phases = max(1, self.phase_counts.get(jid, 4))
            actions[jid] = self._step % n_phases
        self._step += 1
        return actions


class ActuatedController:
    """Extends the current phase while queues grow; switches otherwise.

    This is a simplified max-pressure / actuated heuristic: extend green
    on the currently served phase if its queue exceeds the average across
    competing phases; switch to the phase with the longest queue otherwise.
    """

    def __init__(self, junction_ids: list[str], phase_counts: dict[str, int]) -> None:
        self.junction_ids = junction_ids
        self.phase_counts = phase_counts
        self._current: dict[str, int] = {jid: 0 for jid in junction_ids}
        self._hold_count: dict[str, int] = {jid: 0 for jid in junction_ids}
        self.max_hold = 6  # max action intervals before forced switch

    def act(self, observations: dict[str, np.ndarray] | None = None) -> dict[str, int]:
        if observations is None:
            # Fallback to rotation
            actions = {}
            for jid in self.junction_ids:
                n_phases = max(1, self.phase_counts.get(jid, 4))
                self._current[jid] = (self._current[jid] + 1) % n_phases
                actions[jid] = self._current[jid]
            return actions

        actions = {}
        for jid in self.junction_ids:
            obs = observations.get(jid)
            n_phases = max(1, self.phase_counts.get(jid, 4))
            if obs is None or obs.size < 8:
                self._current[jid] = (self._current[jid] + 1) % n_phases
                actions[jid] = self._current[jid]
                continue

            queues = obs[: min(8, obs.size)].tolist()
            mean_q = float(np.mean(queues)) if queues else 0.0

            lanes_per_phase = max(1, len(queues) // n_phases)
            phase_queues = []
            for p in range(n_phases):
                start = p * lanes_per_phase
                end = min(start + lanes_per_phase, len(queues))
                phase_queues.append(float(np.mean(queues[start:end])) if start < end else 0.0)

            cur = self._current[jid]
            cur_q = phase_queues[cur] if cur < len(phase_queues) else 0.0

            if cur_q >= mean_q and self._hold_count[jid] < self.max_hold:
                self._hold_count[jid] += 1
                actions[jid] = cur
            else:
                best = int(np.argmax(phase_queues))
                if best == cur:
                    best = (cur + 1) % n_phases
                self._current[jid] = best
                self._hold_count[jid] = 0
                actions[jid] = best

        return actions


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def _make_env(env_name: str, seed: int) -> Any:
    """Create the appropriate environment wrapper."""
    if env_name in SUMO_ENVS:
        from envs.sumo_env import SumoEnv
        size = env_name.replace("sumo_", "")
        return SumoEnv(name=size, seed=seed)
    elif env_name in CITYFLOW_ENVS:
        from envs.cityflow_env import CityFlowEnv
        city = env_name.replace("cityflow_", "")
        return CityFlowEnv(name=city, seed=seed)
    else:
        raise ValueError(f"Unknown environment: {env_name}")


def _get_phase_counts(env: Any, env_name: str) -> dict[str, int]:
    """Get phase counts for each junction from the environment."""
    phase_counts: dict[str, int] = {}
    if env_name in SUMO_ENVS:
        import traci  # type: ignore
        for jid in env.junction_ids:
            programs = traci.trafficlight.getAllProgramLogics(jid)
            phase_counts[jid] = len(programs[0].phases) if programs else 4
    elif env_name in CITYFLOW_ENVS:
        for jid in env.junction_ids:
            legal = env.get_legal_phases(jid)
            phase_counts[jid] = max(legal) + 1 if legal else 4
    return phase_counts


# ---------------------------------------------------------------------------
# Single baseline evaluation run
# ---------------------------------------------------------------------------

def run_baseline(
    env_name: str,
    controller_name: str,
    episodes: int,
    seed: int,
) -> dict[str, Any]:
    """Run one baseline controller and collect metrics.

    Returns:
        Dictionary with per-episode QL, Delay, Throughput.
    """
    env = _make_env(env_name, seed)

    episode_qls: list[float] = []
    episode_delays: list[float] = []
    episode_throughputs: list[float] = []

    try:
        for ep in range(episodes):
            observations = env.reset()
            phase_counts = _get_phase_counts(env, env_name)

            if controller_name == "fixed_cycle":
                controller = FixedCycleController(env.junction_ids, phase_counts)
            else:
                controller = ActuatedController(env.junction_ids, phase_counts)

            step_qls: list[float] = []
            step_delays: list[float] = []
            step_throughputs: list[float] = []
            max_steps = env.max_steps // env.action_interval

            for _ in range(max_steps):
                actions = controller.act(observations)
                observations, rewards, dones, info = env.step(actions)

                queues = [float(np.mean(obs[: min(8, obs.size)])) for obs in observations.values()]
                waits = [float(np.mean(obs[8: min(16, obs.size)])) for obs in observations.values() if obs.size > 8]
                step_qls.append(float(np.mean(queues)) if queues else 0.0)
                step_delays.append(float(np.mean(waits)) if waits else 0.0)
                step_throughputs.append(float(info.get("arrived", 0)))

                if all(dones.values()):
                    break

            episode_qls.append(_mean(step_qls))
            episode_delays.append(_mean(step_delays))
            episode_throughputs.append(_mean(step_throughputs))
            print(
                f"  [{controller_name}] seed={seed} ep={ep+1}/{episodes}: "
                f"QL={episode_qls[-1]:.3f}, Delay={episode_delays[-1]:.3f}, "
                f"Throughput={episode_throughputs[-1]:.3f}",
                flush=True,
            )
    finally:
        env.close()

    return {
        "controller": controller_name,
        "seed": seed,
        "episodes": episodes,
        "per_episode_ql": episode_qls,
        "per_episode_delay": episode_delays,
        "per_episode_throughput": episode_throughputs,
        "mean_ql": _mean(episode_qls),
        "mean_delay": _mean(episode_delays),
        "mean_throughput": _mean(episode_throughputs),
        "std_ql": _std(episode_qls),
        "std_delay": _std(episode_delays),
        "std_throughput": _std(episode_throughputs),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure fixed-cycle and actuated baselines")
    parser.add_argument(
        "--env",
        required=True,
        choices=ALL_ENVS + ["all", "sumo", "cityflow"],
        help="Environment to evaluate, or 'all'/'sumo'/'cityflow' for suites.",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per seed.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds.")
    parser.add_argument(
        "--output",
        default="results/baselines/",
        help="Output directory.",
    )
    return parser.parse_args()


def _resolve_envs(env_arg: str) -> list[str]:
    """Expand suite names to individual env names."""
    if env_arg == "all":
        return list(ALL_ENVS)
    elif env_arg == "sumo":
        return [e for e in ALL_ENVS if e in SUMO_ENVS]
    elif env_arg == "cityflow":
        return [e for e in ALL_ENVS if e in CITYFLOW_ENVS]
    else:
        return [env_arg]


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    envs = _resolve_envs(args.env)

    for env_name in envs:
        print(f"\n{'#'*60}", flush=True)
        print(f"  BASELINES: {env_name}", flush=True)
        print(f"{'#'*60}", flush=True)

        output_dir = ROOT / args.output / env_name
        output_dir.mkdir(parents=True, exist_ok=True)

        all_results: dict[str, list[dict[str, Any]]] = {"fixed_cycle": [], "actuated": []}

        for controller_name in ["fixed_cycle", "actuated"]:
            print(f"\n{'='*60}", flush=True)
            print(f"  Running {controller_name} baseline on {env_name}", flush=True)
            print(f"{'='*60}", flush=True)
            for seed in seeds:
                result = run_baseline(env_name, controller_name, args.episodes, seed)
                all_results[controller_name].append(result)

        # Aggregate across seeds
        summary: dict[str, Any] = {"env": env_name, "seeds": seeds, "episodes_per_seed": args.episodes}
        for controller_name in ["fixed_cycle", "actuated"]:
            runs = all_results[controller_name]
            all_ql = [ep_ql for r in runs for ep_ql in r["per_episode_ql"]]
            all_delay = [ep_d for r in runs for ep_d in r["per_episode_delay"]]
            all_tp = [ep_t for r in runs for ep_t in r["per_episode_throughput"]]

            summary[controller_name] = {
                "mean_ql": _mean(all_ql),
                "std_ql": _std(all_ql),
                "mean_delay": _mean(all_delay),
                "std_delay": _std(all_delay),
                "mean_throughput": _mean(all_tp),
                "std_throughput": _std(all_tp),
                "n_samples": len(all_ql),
                "per_seed": runs,
            }

        # Pick the stronger baseline for each metric (harder comparison for PredGAT)
        fc = summary["fixed_cycle"]
        act = summary["actuated"]
        summary["recommended_baselines"] = {
            "QL": min(fc["mean_ql"], act["mean_ql"]),
            "Delay": min(fc["mean_delay"], act["mean_delay"]),
            "Throughput": max(fc["mean_throughput"], act["mean_throughput"]),
        }

        output_path = output_dir / "baselines.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n✓ Baselines written to {output_path}", flush=True)
        print(f"\nRecommended baselines for {env_name}:", flush=True)
        for k, v in summary["recommended_baselines"].items():
            print(f"  {k}: {v:.4f}", flush=True)


if __name__ == "__main__":
    main()
