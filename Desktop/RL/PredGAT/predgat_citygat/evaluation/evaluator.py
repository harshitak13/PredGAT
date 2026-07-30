"""Checkpoint evaluator."""

from __future__ import annotations

import json
import time
import uuid
import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from evaluation.metrics import DEFAULT_BASELINES, MetricsAccumulator, composite_score
from models.civic_context import temporal_embedding
from models.gat_dqn import GATDQN
from safegat.intervention_gate import InterventionGate
from training.trainer import PredGATCityGATTrainer


class Evaluator:
    """Runs no-exploration evaluation from a saved checkpoint.

    Args:
        checkpoint: Checkpoint path.
        env_name: Environment key.
        llm_backend: Backend ID.
        n_eval_episodes: Number of episodes.
        output: Output directory.
        flags: Optional ablation/eval flags.
    """

    def __init__(
        self,
        checkpoint: str,
        env_name: str,
        llm_backend: str,
        n_eval_episodes: int = 10,
        output: str = "results/eval/",
        flags: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.env_name = env_name
        self.llm_backend = llm_backend
        self.n_eval_episodes = n_eval_episodes
        self.output = Path(output)
        self.flags = flags or {}
        self.seed = seed
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"eval_{env_name}_{llm_backend}_s{seed}_{timestamp}_{uuid.uuid4().hex[:8]}"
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
        """Run evaluation and write JSON metrics.

        Returns:
            Metrics dictionary.
        """

        self.run_dir.mkdir(parents=True, exist_ok=True)
        ckpt = torch.load(self.checkpoint, map_location="cpu") if self.checkpoint.exists() else {}
        with open(self._config_path(), encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        config["training"]["episodes"] = self.n_eval_episodes
        config["training"]["epsilon_start"] = 0.0
        config["training"]["epsilon_end"] = 0.0
        temp_config = self.run_dir / "eval_config.yaml"
        with open(temp_config, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f)
        variant = str(self.flags.get("variant", "V5_PredGAT_CityGAT_full"))
        if self.flags.get("no_llm", False):
            variant = "V1_GAT_DQN_only" if self.flags.get("no_citygat", False) and self.flags.get("no_predgat", False) else variant
        trainer = PredGATCityGATTrainer(str(temp_config), self.env_name, self.llm_backend, str(self.run_dir), seed=self.seed, variant=variant)
        trainer.run_dir = self.run_dir / "policy"
        trainer.checkpoint_dir = trainer.run_dir / "checkpoints"
        trainer.logs_dir = trainer.run_dir / "logs"
        if self.flags.get("uniform_llm", False):
            trainer.flags["uniform_llm"] = True
        if self.flags.get("no_predgat", False):
            trainer.flags["use_predgat"] = False
        if self.flags.get("no_citygat", False):
            trainer.flags["use_citygat"] = False
            trainer.flags["use_shaped_reward"] = False
        if self.flags.get("no_llm", False):
            trainer.flags["use_llm"] = False
            trainer.gateway = None
        # Fix 4: re-wire LLM gateway after flag mutations.
        # The trainer constructor gates gateway creation on flags, but flags are
        # mutated above *after* construction, so the gateway may be None even
        # when llm_backend is real. Re-create it here when needed.
        if trainer.flags.get("use_llm", False) and self.llm_backend != "none" and trainer.gateway is None:
            from llm.llm_gateway import LLMGateway
            trainer.gateway = LLMGateway()
        result = self._run_fixed_policy(trainer, ckpt)
        accumulator = MetricsAccumulator()
        for row in result["step_rows"]:
            accumulator.update_from_step(row)
        metrics = accumulator.summary()
        # Fix 3 + 4: pass fixed baselines so composite score uses real denominators
        # rather than self-normalising (which always gives ~50).
        baseline_normalizers = dict(DEFAULT_BASELINES)
        baseline_normalizers.update(self.flags.get("baseline_normalizers", {}))
        metrics["composite"] = composite_score(metrics, normalizers=baseline_normalizers)
        metrics["run_id"] = self.run_id
        metrics["run_dir"] = str(self.run_dir)
        metrics["checkpoint"] = str(self.checkpoint)
        metrics["checkpoint_run"] = self.checkpoint.parent.parent.name if self.checkpoint.parent.name == "checkpoints" else ""
        metrics["variant"] = variant
        metrics["llm_backend"] = self.llm_backend
        metrics["flags"] = {
            "no_llm": bool(self.flags.get("no_llm", False)),
            "uniform_llm": bool(self.flags.get("uniform_llm", False)),
            "no_predgat": bool(self.flags.get("no_predgat", False)),
            "no_citygat": bool(self.flags.get("no_citygat", False)),
        }
        metrics["seed"] = self.seed
        metrics["episodes"] = self.n_eval_episodes
        output_path = self.run_dir / "metrics.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    def _run_fixed_policy(self, trainer: PredGATCityGATTrainer, ckpt: dict[str, Any]) -> dict[str, Any]:
        """Evaluate checkpoint without optimizer updates or exploration."""

        step_rows: list[dict[str, Any]] = []
        observations = trainer.env.reset()
        augmented, _, _ = trainer._augment(observations, 0)
        legal = trainer._legal_map()
        legal_action_dim = trainer._action_dim_from_legal(legal)
        ckpt_action_dim = self._checkpoint_action_dim(ckpt)
        action_dim = max(legal_action_dim, ckpt_action_dim or 0)
        trainer._ensure_models(augmented.shape[1], action_dim)
        if ckpt:
            trainer.gat.load_state_dict(ckpt.get("gat_dqn_state", trainer.gat.state_dict()), strict=False)
            trainer.target_gat.load_state_dict(ckpt.get("target_net_state", trainer.target_gat.state_dict()), strict=False)
            for model, state in zip(trainer.world_model.models, ckpt.get("world_model_states", [])):
                model.load_state_dict(state, strict=False)
        trainer.gat.eval()
        trainer.target_gat.eval()
        trainer.world_model.eval()
        try:
            for episode in range(self.n_eval_episodes):
                if episode > 0:
                    observations = trainer.env.reset()
                for _ in range(
                    int(trainer.config["env"]["max_steps_per_episode"])
                    // trainer.config["env"].get("action_interval", 10)
                ):
                    augmented, contexts, civic_vectors = trainer._augment(observations, trainer.env.step_count)
                    legal = trainer._legal_map()
                    adjacency = trainer._adjacency()
                    state_t = torch.tensor(augmented, dtype=torch.float32, device=trainer.device)
                    with torch.no_grad():
                        q_values = trainer.gat(state_t, adjacency)
                    action_list = GATDQN.select_actions(q_values.detach().cpu(), [legal[n] for n in trainer.node_ids], 0.0)
                    rl_actions = {node: action_list[idx] for idx, node in enumerate(trainer.node_ids)}
                    messages, risk_scores, prompt_contexts = trainer._score_nodes(
                        observations,
                        augmented,
                        contexts,
                        civic_vectors,
                        rl_actions,
                        legal,
                        q_values,
                        adjacency,
                    )
                    selected = (
                        list(trainer.node_ids)
                        if trainer.flags["uniform_llm"]
                        else InterventionGate.select_top_k(risk_scores, trainer.config["safegat"]["K_budget"])
                    )
                    llm_decisions = trainer.get_event_loop().run_until_complete(
                        trainer._maybe_llm(selected, rl_actions, legal, prompt_contexts, 10**9)
                    )
                    final_actions = {}
                    adjusted = 0
                    config_faults = 0
                    illegal_candidates = 0
                    use_proj = trainer.flags.get("use_safety_projection", True)
                    for node in trainer.node_ids:
                        candidate = llm_decisions.get(node).final_phase if node in llm_decisions else rl_actions[node]
                        illegal_candidates += int(candidate not in legal[node])
                        if use_proj:
                            projected, safety_adjusted, config_fault = trainer.projector.project(
                                candidate,
                                legal[node],
                                current_phase=trainer.env.get_current_phase(node),
                                elapsed_green=trainer.env.get_phase_duration_elapsed(node),
                                junction_id=node,
                            )
                            adjusted += int(safety_adjusted)
                            config_faults += int(config_fault)
                        else:
                            # V1 (GAT-DQN only) - no safety projection; apply
                            # candidate directly, falling back only if illegal.
                            projected = candidate if candidate in legal[node] else legal[node][0]
                        final_actions[node] = projected
                    sim_step_before = trainer.env.step_count
                    next_obs, rewards, dones, info = trainer.env.step(final_actions)
                    next_augmented, _, _ = trainer._augment(next_obs, trainer.env.step_count)
                    wm_loss, wm_variance = self._world_model_step_diagnostics(
                        trainer,
                        augmented,
                        next_augmented,
                        final_actions,
                        messages,
                        adjacency,
                        sim_step_before,
                    )
                    queues = [float(np.mean(obs[: min(8, obs.size)])) for obs in next_obs.values()]
                    waits = [float(np.mean(obs[8: min(16, obs.size)])) for obs in next_obs.values() if obs.size > 8]
                    q_max = float(trainer.config["env"].get("q_max", 30.0))
                    kappa = float(trainer.config["predgat"].get("kappa", 0.85))
                    spillback_correct = self._spillback_accuracy(next_obs, prompt_contexts, q_max, kappa)
                    clearance_bonus = self._clearance_bonus(trainer, next_obs, contexts, final_actions)
                    step_rows.append(
                        {
                            "queue_length": float(np.mean(queues)) if queues else 0.0,
                            "delay": float(np.mean(waits)) if waits else 0.0,
                            "throughput": float(info.get("arrived", 0)),
                            "llm_invoked": bool(selected),
                            "llm_decision": "override"
                            if any(decision.decision == "override" for decision in llm_decisions.values())
                            else "accept",
                            "safety_adjusted": adjusted / max(1, len(trainer.node_ids)),
                            "safety_violation": (config_faults + illegal_candidates) / max(1, len(trainer.node_ids)),
                            "latency_ms": float(np.mean([d.latency_ms for d in llm_decisions.values()]))
                            if llm_decisions
                            else None,
                            "wm_loss": wm_loss,
                            "wm_variance": wm_variance,
                            "imagined_transition_fraction": self._imagined_fraction_used(),
                            "spillback_prediction_correct": spillback_correct,
                            "corridor_clear": float(
                                np.mean([prompt_contexts[n].get("predicted_corridor_clear_rl", True) for n in prompt_contexts])
                            )
                            if prompt_contexts
                            else 1.0,
                            "civic_trigger": any(bool(contexts[n].get("ev_context", {}).get("ev_active", False)) for n in contexts),
                            "clearance_bonus": clearance_bonus,
                            "trigger_reason": "uniform_llm" if trainer.flags["uniform_llm"] else "risk_top_k",
                        }
                    )
                    observations = next_obs
                    if all(dones.values()):
                        break
        finally:
            trainer.env.close()
        return {"step_rows": step_rows}

    @staticmethod
    def _checkpoint_action_dim(ckpt: dict[str, Any]) -> int | None:
        """Infer the saved Q-head action dimension from a checkpoint."""

        state = ckpt.get("gat_dqn_state")
        if not isinstance(state, dict):
            return None
        for key in ("q_mlp.2.weight", "q_mlp.2.bias"):
            value = state.get(key)
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
        return None

    @staticmethod
    def _world_model_step_diagnostics(
        trainer: PredGATCityGATTrainer,
        augmented: np.ndarray,
        next_augmented: np.ndarray,
        final_actions: dict[str, int],
        messages: dict[str, Any],
        adjacency: torch.Tensor,
        sim_step: int,
    ) -> tuple[float, float]:
        """Measure one-step world-model prediction error on the evaluated transition."""

        state_t = torch.tensor(augmented, dtype=torch.float32, device=trainer.device)
        target_t = torch.tensor(next_augmented, dtype=torch.float32, device=trainer.device)
        actions_t = torch.tensor([final_actions[n] for n in trainer.node_ids], dtype=torch.long, device=trainer.device)
        meta = {"messages": {k: v.to_vector().tolist() for k, v in messages.items()}, "sim_step": sim_step}
        intent = trainer._intent_edges_from_meta(meta, int(trainer.world_model.models[0].edge_encoder.in_features))
        tau = torch.tensor(temporal_embedding(float(sim_step)), dtype=torch.float32, device=trainer.device)
        with torch.no_grad():
            pred, variance = trainer.world_model(state_t, actions_t, intent, adjacency, tau)
            loss = F.mse_loss(pred, target_t)
        return float(loss.detach().cpu().item()), float(variance.mean().detach().cpu().item())

    @staticmethod
    def _spillback_accuracy(
        next_obs: dict[str, np.ndarray],
        prompt_contexts: dict[str, dict[str, Any]],
        q_max: float,
        kappa: float,
    ) -> float:
        correct = []
        for node, obs in next_obs.items():
            predicted = bool(prompt_contexts.get(node, {}).get("predicted_overflow_rl", False))
            actual_queue = float(np.mean(obs[: min(8, obs.size)])) if obs.size else 0.0
            actual = actual_queue > kappa * q_max
            correct.append(float(predicted == actual))
        return float(np.mean(correct)) if correct else 0.0

    @staticmethod
    def _clearance_bonus(
        trainer: PredGATCityGATTrainer,
        next_obs: dict[str, np.ndarray],
        contexts: dict[str, Any],
        final_actions: dict[str, int],
    ) -> float:
        bonuses = []
        for node, obs in next_obs.items():
            context = contexts.get(node, {"junction_id": node})
            ev_context = context.get("ev_context", {}) if isinstance(context, dict) else {}
            phase_allows_ev = bool(
                isinstance(ev_context, dict)
                and ev_context.get("ev_active", False)
                and node in set(ev_context.get("ev_planned_route", []))
                and final_actions.get(node, 0) in trainer.env.get_legal_phases(node)
            )
            _, components = trainer.reward_fn.compute(
                obs[: min(8, obs.size)],
                trainer.prev_queue.get(node, 0.0),
                context,
                phase_allows_EV_approach=phase_allows_ev,
                q_ev_lane=float(np.mean(obs[: min(8, obs.size)])) if obs.size else 0.0,
            )
            bonuses.append(float(components.get("clearance_bonus", 0.0)))
        return float(np.mean(bonuses)) if bonuses else 0.0

    @staticmethod
    def _imagined_fraction_used() -> float:
        """Fixed-policy evaluation uses only simulator transitions."""

        return 0.0
