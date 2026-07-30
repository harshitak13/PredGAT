"""Offline pretraining for PredGAT-CityGAT.

The pretrainer uses real transition tuples, either loaded from disk or collected
from SUMO/CityFlow with a non-learning behavior policy, and optimizes the same
GAT-DQN and world-model losses used by online training.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.replay_buffer import Transition
from training.trainer import PredGATCityGATTrainer


class OfflinePretrainer:
    """Collect/load offline transitions and pretrain model components."""

    def __init__(
        self,
        config_path: str,
        env_name: str,
        output_dir: str = "results/offline_pretrain/",
        seed: int = 42,
        variant: str = "V5_PredGAT_CityGAT_full",
    ) -> None:
        self.trainer = PredGATCityGATTrainer(config_path, env_name, "none", output_dir, seed, variant)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"offline_{env_name}_{timestamp}_{uuid.uuid4().hex[:8]}"
        self.run_dir = Path(output_dir) / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def load_dataset(self, dataset: str) -> int:
        """Load transitions from a compressed NPZ file."""

        data = np.load(dataset, allow_pickle=True)
        required = ["states", "actions", "rewards", "next_states", "dones"]
        missing = [key for key in required if key not in data]
        if missing:
            raise RuntimeError(f"Offline dataset is missing arrays: {missing}")
        count = int(len(data["states"]))
        for idx in range(count):
            self.trainer.real_buffer.append(
                Transition(
                    state=np.asarray(data["states"][idx], dtype=np.float32),
                    action=np.asarray(data["actions"][idx], dtype=np.int64),
                    reward=np.asarray(data["rewards"][idx], dtype=np.float32),
                    next_state=np.asarray(data["next_states"][idx], dtype=np.float32),
                    done=np.asarray(data["dones"][idx], dtype=np.float32),
                    meta={},
                )
            )
        sample = self.trainer.real_buffer.data[0]
        max_action = max(int(np.max(np.asarray(t.action))) for t in self.trainer.real_buffer.data)
        self.trainer._ensure_models(sample.state.shape[1], max_action + 1)
        return count

    def collect_dataset(self, steps: int, policy: str = "fixed_time", save_path: str | None = None) -> int:
        """Collect transition tuples from the configured simulator."""

        observations = self.trainer.env.reset()
        collected = 0
        arrays: dict[str, list[np.ndarray]] = {
            "states": [],
            "actions": [],
            "rewards": [],
            "next_states": [],
            "dones": [],
        }
        try:
            while collected < steps:
                sim_step = self.trainer.env.step_count
                augmented, contexts, _ = self.trainer._augment(observations, sim_step)
                legal = self.trainer._legal_map()
                self.trainer._ensure_models(augmented.shape[1], self.trainer._action_dim_from_legal(legal))
                actions = self._behavior_actions(legal, policy, collected)
                next_obs, rewards, dones, info = self.trainer.env.step(actions)
                next_augmented, _, _ = self.trainer._augment(next_obs, self.trainer.env.step_count)
                reward_values = self.trainer._shape_rewards(next_obs, contexts)
                transition = Transition(
                    state=augmented,
                    action=np.asarray([actions[n] for n in self.trainer.node_ids], dtype=np.int64),
                    reward=np.asarray([reward_values[n] for n in self.trainer.node_ids], dtype=np.float32),
                    next_state=next_augmented,
                    done=np.asarray([dones[n] for n in self.trainer.node_ids], dtype=np.float32),
                    meta={"info": info, "behavior_policy": policy, "sim_step": sim_step},
                )
                self.trainer.real_buffer.append(transition)
                for key in arrays:
                    arrays[key].append(getattr(transition, key[:-1] if key.endswith("s") else key))
                observations = next_obs
                collected += 1
                if all(dones.values()):
                    observations = self.trainer.env.reset()
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(save_path, **{key: np.asarray(values) for key, values in arrays.items()})
        finally:
            self.trainer.env.close()
        return collected

    def _behavior_actions(self, legal: dict[str, list[int]], policy: str, step: int) -> dict[str, int]:
        if policy == "random":
            return {node: int(np.random.choice(phases or [0])) for node, phases in legal.items()}
        if policy == "fixed_time":
            return {node: int((phases or [0])[(step // 3) % max(1, len(phases or [0]))]) for node, phases in legal.items()}
        if policy == "current":
            return {node: self.trainer.env.get_current_phase(node) for node in legal}
        raise RuntimeError(f"Unknown offline behavior policy: {policy}")

    def pretrain(self, updates: int = 1000) -> dict[str, Any]:
        """Run offline optimization updates and save a compatible checkpoint."""

        if len(self.trainer.real_buffer) == 0:
            raise RuntimeError("No offline transitions available. Provide --dataset or --collect_steps > 0.")
        self.trainer.checkpoint_dir = self.run_dir / "checkpoints"
        self.trainer.logs_dir = self.run_dir / "logs"
        self.trainer.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.trainer.logs_dir.mkdir(parents=True, exist_ok=True)
        losses = []
        wm_loss = 1.0
        for step in range(updates):
            wm_loss = self.trainer._learn(step, wm_loss)
            losses.append(float(wm_loss))
        self.trainer._save_checkpoint(0, updates, [{"episode": 0, "episode_reward": 0.0, "wm_loss_mean": wm_loss}])
        summary = {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "transitions": len(self.trainer.real_buffer),
            "updates": updates,
            "wm_loss_mean": float(np.mean(losses)) if losses else 0.0,
            "checkpoint_dir": str(self.trainer.checkpoint_dir),
        }
        with open(self.run_dir / "offline_pretrain_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
