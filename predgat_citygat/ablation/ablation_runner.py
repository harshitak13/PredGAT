"""Six-variant PredGAT-CityGAT ablation runner."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from training.trainer import PredGATCityGATTrainer

VARIANTS = {
    "V1_GAT_DQN_only": "GAT-DQN, no LLM, no world model, no civic context",
    "V2_SafeGAT": "Reactive gating plus LLM plus safety projection",
    "V3_PredGAT_only": "World-model predictive gating, no civic context",
    "V4_CityGAT_only": "Civic context plus shaped reward, no world model",
    "V5_PredGAT_CityGAT_full": "Full system",
    "V6_Uniform_LLM": "Full system but LLM at every intersection every step",
}

# Per-dataset baseline normalizers so composite scores are dataset-calibrated.
DATASET_BASELINES: dict[str, dict[str, float]] = {
    "sumo_4x4":          {"QL": 15.0, "Delay": 40.0, "Throughput": 5.0},
    "sumo_7x28":         {"QL": 18.0, "Delay": 50.0, "Throughput": 8.0},
    "cityflow_jinan":    {"QL": 12.0, "Delay": 35.0, "Throughput": 4.0},
    "cityflow_hangzhou": {"QL": 14.0, "Delay": 38.0, "Throughput": 5.0},
    "cityflow_newyork":  {"QL": 18.0, "Delay": 50.0, "Throughput": 8.0},
}


class AblationRunner:
    """Runs requested ablation variants.

    Args:
        env_name: Environment key.
        variants: Variant list or ``all``.
        n_eval_episodes: Episodes per variant.
        output: Output directory.
        llm_backend: LLM backend.
    """

    def __init__(
        self,
        env_name: str,
        variants: str = "all",
        n_eval_episodes: int = 10,
        output: str = "results/ablation/",
        llm_backend: str = "none",
        baseline_normalizers: dict[str, float] | None = None,
    ) -> None:
        self.env_name = env_name
        self.variants = list(VARIANTS) if variants == "all" else [v.strip() for v in variants.split(",")]
        self.n_eval_episodes = n_eval_episodes
        self.output = Path(output)
        self.llm_backend = llm_backend
        self.baseline_normalizers = baseline_normalizers or {}
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"ablation_{env_name}_{timestamp}_{uuid.uuid4().hex[:8]}"
        self.run_dir = self.output / "runs" / self.run_id

    def _config_path(self) -> str:
        mapping = {
            "sumo_4x4": "configs/sumo_4x4.yaml",
            "sumo_7x28": "configs/sumo_7x28.yaml",
            "cityflow_jinan": "configs/cityflow_jinan.yaml",
            "cityflow_hangzhou": "configs/cityflow_hangzhou.yaml",
            "cityflow_newyork": "configs/cityflow_newyork.yaml",
        }
        return mapping[self.env_name]

    def run(self) -> dict[str, Any]:
        """Run ablation variants and write a comparison table.

        Returns:
            Variant results.
        """

        self.run_dir.mkdir(parents=True, exist_ok=True)
        baselines = dict(DATASET_BASELINES.get(self.env_name, {"QL": 15.0, "Delay": 40.0, "Throughput": 5.0}))
        baselines.update(self.baseline_normalizers)
        results: dict[str, Any] = {}
        shared_checkpoint = None
        for variant in self.variants:
            backend = "none" if variant == "V1_GAT_DQN_only" else self.llm_backend
            trainer = PredGATCityGATTrainer(
                self._config_path(), self.env_name, backend, str(self.run_dir), seed=42, variant=variant
            )
            trainer.run_dir = self.run_dir / variant
            trainer.checkpoint_dir = trainer.run_dir / "checkpoints"
            trainer.logs_dir = trainer.run_dir / "logs"
            trainer.config["training"]["episodes"] = self.n_eval_episodes
            result = trainer.train()
            if shared_checkpoint is None:
                checkpoints = sorted(Path(result.get("checkpoint_dir", "")).glob("*.pt"))
                shared_checkpoint = str(checkpoints[-1]) if checkpoints else ""
            last = result.get("last", {})
            results[variant] = {
                "description": VARIANTS.get(variant, ""),
                "result": result,
                "shared_backbone": shared_checkpoint,
                # Surface key training signal metrics for easy cross-variant comparison
                "mean_reward_per_step": last.get("mean_reward_per_step"),
                "episode_reward": last.get("episode_reward"),
                "wm_loss_mean": last.get("wm_loss_mean"),
                "epsilon_final": last.get("epsilon"),
            }

        summary = {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "env": self.env_name,
            "baselines_used": baselines,
            "variants": results,
        }
        with open(self.run_dir / f"{self.env_name}_ablation.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Print a quick comparison table to stdout for easy inspection
        print(f"\n{'Variant':<30} {'mean_r/step':>12} {'ep_reward':>12} {'wm_loss':>10}")
        print("-" * 70)
        for variant, data in results.items():
            r = data.get("mean_reward_per_step")
            er = data.get("episode_reward")
            wm = data.get("wm_loss_mean")
            nan = float("nan")
            print(
                f"{variant:<30} {(r if r is not None else nan):>12.4f} "
                f"{(er if er is not None else nan):>12.3f} "
                f"{(wm if wm is not None else nan):>10.6f}"
            )
        print()
        return summary
