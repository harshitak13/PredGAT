"""End-to-end PredGAT-CityGAT trainer."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from citygat.civic_context_module import CivicContextModule
from citygat.shaped_reward import ShapedReward
from envs.cityflow_env import CityFlowEnv
from envs.sumo_env import SumoEnv
from llm.llm_gateway import LLMGateway
from llm.prompt_builder import build_intervention_prompt
from models.civic_context import build_augmented_state, emergency_vector, incident_vector, temporal_embedding, vulnerable_vector
from models.gat_dqn import GATDQN
from models.world_model import WorldModelEnsemble
from predgat.intent_communication import IntentMessage, build_intent_edges
from predgat.predictive_risk import PredictiveRisk, PredictiveRiskWeights
from predgat.world_model_rollout import RolloutSummary, WorldModelRollout
from safegat.anomaly_detector import AnomalyDetector
from safegat.intervention_gate import InterventionGate, RiskWeights
from safegat.safety_projection import SafetyProjection
from training.dyna_buffer import DynaBuffer
from training.replay_buffer import ReplayBuffer, Transition


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Base seed.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class PredGATCityGATTrainer:
    """Training loop for PredGAT-CityGAT and ablation variants.

    Args:
        config_path: YAML config path.
        env_name: Environment key.
        llm_backend: Backend ID or ``none``.
        output_dir: Results directory.
        seed: Random seed.
        variant: Ablation variant name.
    """

    def __init__(
        self,
        config_path: str,
        env_name: str,
        llm_backend: str = "none",
        output_dir: str = "results/",
        seed: int = 42,
        variant: str = "V5_PredGAT_CityGAT_full",
    ) -> None:
        set_seed(seed)
        self.config_path = str(Path(config_path).resolve())
        with open(self.config_path, encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}
        self.env_name = env_name
        self.llm_backend = llm_backend
        self.output_dir = Path(output_dir).resolve()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        clean_variant = variant.replace("/", "_").replace(" ", "_")
        self.run_id = f"{env_name}_{llm_backend}_{clean_variant}_{timestamp}_{uuid.uuid4().hex[:8]}"
        self.run_dir = self.output_dir / "runs" / self.run_id
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.logs_dir = self.run_dir / "logs"
        self.seed = seed
        self.variant = variant
        self.flags = self._variant_flags(variant)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}", flush=True)
        self.env = self._make_env()
        self.node_ids = list(self.env.get_graph().nodes)
        self.node_to_idx = {node: idx for idx, node in enumerate(self.node_ids)}
        self.civic_module = CivicContextModule(**self._civic_kwargs())
        self.reward_fn = ShapedReward(q_max=self.config["env"].get("q_max", 30.0))
        self.anomaly = AnomalyDetector(
            q_max=self.config["env"].get("q_max", 30.0),
            alpha_ema=self.config["safegat"].get("alpha_ema", 0.05),
            tau_q=self.config["safegat"].get("tau_q", 3.0),
        )
        self.gate = self._make_gate()
        self.pred_risk = self._make_pred_risk()
        self.projector = SafetyProjection(
            g_min=self.config["env"].get("min_green_time", 10),
            yellow_time=self.config["env"].get("yellow_time", 0),
            max_phase_skip=self.config.get("safegat", {}).get("max_phase_skip", 1),
        )
        self.real_buffer = ReplayBuffer(
            self.config["training"]["replay_buffer_size"],
            seed,
            prioritised=True,
            alpha=float(self.config["training"].get("per_alpha", 0.6)),
            beta_start=float(self.config["training"].get("per_beta_start", 0.4)),
            beta_end=float(self.config["training"].get("per_beta_end", 1.0)),
        )
        self.imagine_buffer = DynaBuffer(self.config["training"]["dyna_buffer_size"], seed + 1)
        self.gateway = LLMGateway() if llm_backend != "none" and self.flags["use_llm"] else None
        self.model_ready = False
        self.prev_queue = {node: 0.0 for node in self.node_ids}
        self._loop = None

    def get_event_loop(self) -> asyncio.AbstractEventLoop:
        """Get or create the persistent asyncio event loop.

        Returns:
            The event loop.
        """
        if self._loop is None or self._loop.is_closed():
            try:
                self._loop = asyncio.get_event_loop()
            except RuntimeError:
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
        return self._loop

    @staticmethod
    def _variant_flags(variant: str) -> dict[str, bool]:
        """Return behavioral switches for the named ablation variant."""

        flags = {
            "use_citygat": True,
            "use_predgat": True,
            "use_llm": True,
            "use_safety_projection": True,
            "use_shaped_reward": True,
            "uniform_llm": False,
        }
        if variant == "V1_GAT_DQN_only":
            flags.update(
                {
                    "use_citygat": False,
                    "use_predgat": False,
                    "use_llm": False,
                    "use_safety_projection": False,
                    "use_shaped_reward": False,
                }
            )
        elif variant == "V2_SafeGAT":
            flags.update({"use_citygat": False, "use_predgat": False, "use_shaped_reward": False})
        elif variant == "V3_PredGAT_only":
            flags.update({"use_citygat": False, "use_shaped_reward": False})
        elif variant == "V4_CityGAT_only":
            flags.update({"use_predgat": False})
        elif variant == "V6_Uniform_LLM":
            flags.update({"uniform_llm": True})
        return flags

    def _civic_kwargs(self) -> dict[str, float]:
        citygat = self.config.get("citygat", {})
        return {
            "event_radius": float(citygat.get("event_radius", 1600.0)),
            "incident_radius": float(citygat.get("incident_radius", 400.0)),
        }

    def _make_env(self) -> Any:
        env_cfg = self.config["env"]
        civic_config = self.config.get("citygat", {}).get("data", {})
        if env_cfg["type"] == "sumo":
            return SumoEnv(
                name=env_cfg["name"],
                sumocfg=env_cfg.get("sumocfg"),
                action_interval=env_cfg.get("action_interval", 10),
                max_steps=env_cfg.get("max_steps_per_episode", 3600),
                seed=self.seed,
                civic_config=civic_config,
            )
        return CityFlowEnv(
            name=env_cfg["name"],
            action_interval=env_cfg.get("action_interval", 10),
            max_steps=env_cfg.get("max_steps_per_episode", 3600),
            seed=self.seed,
            civic_config=civic_config,
        )

    def _make_gate(self) -> InterventionGate:
        safe = self.config["safegat"]
        city = self.config["citygat"]
        weights = RiskWeights(
            lambda_u=float(safe.get("lambda_u", 2.0)),
            lambda_a=float(safe.get("lambda_a", 1.5)),
            lambda_q=float(safe.get("lambda_q", 1.0)),
            lambda_w=float(safe.get("lambda_w", 0.5)),
            lambda_s=float(safe.get("lambda_s", 1.0)),
            lambda_civic=float(city.get("lambda_civic", 1.2)),
            lambda_ev_hard=float(city.get("lambda_ev_hard", 1_000_000.0)),
        )
        return InterventionGate(weights, self.config["env"].get("q_max", 30.0), self.config["env"].get("action_interval", 10))

    def _make_pred_risk(self) -> PredictiveRisk:
        cfg = self.config["predgat"]
        weights = PredictiveRiskWeights(
            lambda_var=float(cfg.get("lambda_var", 0.8)),
            lambda_viol=float(cfg.get("lambda_viol", 1.5)),
            beta=float(cfg.get("beta_decay", 0.3)),
            lambda_ev_pred=float(cfg.get("lambda_ev_pred", 3.0)),
            lambda_ped_pred=float(cfg.get("lambda_ped_pred", 1.0)),
            lambda_transit_pred=float(cfg.get("lambda_transit_pred", 0.8)),
            lambda_event_pred=float(cfg.get("lambda_event_pred", 1.3)),
            T_ped_max=float(cfg.get("T_ped_max", 90.0)),
            T_transit_max=float(cfg.get("T_transit_max", 120.0)),
            kappa=float(cfg.get("kappa", 0.85)),
        )
        return PredictiveRisk(weights, self.config["env"].get("q_max", 30.0))

    def _pad_stack(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        max_len = max(len(v) for v in observations.values())
        stacked = np.zeros((len(self.node_ids), max_len), dtype=np.float32)
        for node, obs in observations.items():
            if node in self.node_to_idx:
                stacked[self.node_to_idx[node], : len(obs)] = obs
        return stacked

    @staticmethod
    def _neutral_context(node: str) -> dict[str, Any]:
        return {
            "junction_id": node,
            "ev_context": {
                "ev_active": False,
                "ev_type": "none",
                "ev_gps": (0.0, 0.0),
                "ev_planned_route": [],
                "ev_eta_to_i": float("inf"),
                "ev_urgency": 0.0,
            },
            "event_context": {"active_events": []},
            "incident_context": {"nearby_incidents": []},
            "ped_wait_normalized": 0.0,
            "crossing_active": False,
            "transit_active": False,
            "schedule_deviation_normalized": 0.0,
            "passenger_load_normalized": 0.0,
        }

    def _augment(self, observations: dict[str, np.ndarray], sim_step: int) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        base = self._pad_stack(observations)
        tau = temporal_embedding(float(sim_step))
        augmented = []
        contexts: dict[str, Any] = {}
        civic_vectors: dict[str, np.ndarray] = {}
        for node in self.node_ids:
            context = self.env.get_civic_context(node, sim_step) if self.flags["use_citygat"] else self._neutral_context(node)
            p_vec = self.civic_module.build(context) if self.flags["use_citygat"] else np.zeros(7, dtype=np.float32)
            contexts[node] = context
            civic_vectors[node] = p_vec
            ev_vec = (
                emergency_vector(context.get("ev_context", {}), self.config["env"].get("action_interval", 10))
                if self.flags["use_citygat"]
                else np.zeros(8, dtype=np.float32)
            )
            v_vec = vulnerable_vector(context) if self.flags["use_citygat"] else np.zeros(5, dtype=np.float32)
            i_vec = (
                incident_vector(context.get("incident_context", {}), self.config["citygat"].get("incident_radius", 400.0))
                if self.flags["use_citygat"]
                else np.zeros(3, dtype=np.float32)
            )
            augmented.append(build_augmented_state(base[self.node_to_idx[node]], tau, ev_vec, v_vec, i_vec, p_vec))
        return np.stack(augmented), contexts, civic_vectors

    def _adjacency(self) -> torch.Tensor:
        graph: nx.DiGraph = self.env.get_graph()
        adjacency = np.zeros((len(self.node_ids), len(self.node_ids)), dtype=np.float32)
        for src, dst in graph.edges:
            if src in self.node_to_idx and dst in self.node_to_idx:
                adjacency[self.node_to_idx[dst], self.node_to_idx[src]] = 1.0
        return torch.tensor(adjacency, dtype=torch.float32, device=self.device)

    def _legal_map(self) -> dict[str, list[int]]:
        return {node: self.env.get_legal_phases(node) for node in self.node_ids}

    @staticmethod
    def _action_dim_from_legal(legal: dict[str, list[int]]) -> int:
        return max(1, max((max(phases) if phases else 0) for phases in legal.values()) + 1)

    def _ensure_models(self, input_dim: int, action_dim: int = 4) -> None:
        if self.model_ready:
            return
        model_cfg = self.config["model"]
        self.gat = GATDQN(
            input_dim=input_dim,
            action_dim=action_dim,
            hidden_dim=model_cfg.get("gat_hidden_dim", 64),
            heads=model_cfg.get("gat_heads", 4),
            layers=model_cfg.get("gat_layers", 2),
        ).to(self.device)
        self.target_gat = GATDQN(
            input_dim=input_dim,
            action_dim=action_dim,
            hidden_dim=model_cfg.get("gat_hidden_dim", 64),
            heads=model_cfg.get("gat_heads", 4),
            layers=model_cfg.get("gat_layers", 2),
        ).to(self.device)
        self.target_gat.load_state_dict(self.gat.state_dict())
        intent_dim = 1 + 1 + 1 + 8 + 7 + 1
        self.intent_edge_dim = intent_dim + 1
        self.world_model = WorldModelEnsemble(
            state_dim=input_dim,
            action_dim=action_dim,
            intent_dim=intent_dim,
            ensemble_size=model_cfg.get("world_model_ensemble_size", 5),
            hidden_dim=model_cfg.get("world_model_hidden_dim", 128),
            layers=model_cfg.get("world_model_layers", 3),
            seed=self.seed,
        ).to(self.device)
        training_cfg = self.config["training"]
        self.gat_optimizer = torch.optim.Adam(self.gat.parameters(), lr=float(training_cfg["lr_gat_dqn"]))
        self.wm_optimizers = [
            torch.optim.Adam(model.parameters(), lr=float(training_cfg["lr_world_model"]))
            for model in self.world_model.models
        ]
        self.model_ready = True

    def _beta_real(self, episode: int, wm_loss: float) -> float:
        cfg = self.config["training"]
        if wm_loss >= float(cfg.get("wm_loss_threshold", 0.05)):
            return getattr(self, "_last_beta_real", 1.0)
        anneal_episodes = max(1, int(cfg["episodes"] * cfg.get("beta_anneal_fraction", 0.3)))
        frac = min(max(episode / anneal_episodes, 0.0), 1.0)
        value = float(cfg.get("beta_real_start", 1.0)) + frac * (
            float(cfg.get("beta_real_end", 0.7)) - float(cfg.get("beta_real_start", 1.0))
        )
        self._last_beta_real = value
        return value

    async def _maybe_llm(
        self,
        selected: list[str],
        rl_actions: dict[str, int],
        legal: dict[str, list[int]],
        prompt_contexts: dict[str, dict[str, Any]],
        episode: int,
    ) -> dict[str, Any]:
        if self.gateway is None or episode < self.config["training"].get("llm_warmup_episodes", 50):
            return {}
        decisions = {}
        tasks = []
        for node in selected:
            prompt = build_intervention_prompt(prompt_contexts[node])
            tasks.append(self.gateway.decide(self.llm_backend, prompt, legal[node], rl_actions[node]))
        results = await asyncio.gather(*tasks)
        for node, decision in zip(selected, results):
            decisions[node] = decision
        return decisions

    def train(self) -> dict[str, Any]:
        """Run training and write checkpoints/logs.

        Returns:
            Final metric summary.
        """

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with open(self.logs_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({"config": self.config, "seed": self.seed, "variant": self.variant, "timestamp": time.time()}, f, indent=2)
        total_steps = 0
        wm_loss_value = 1.0
        metrics_history = []
        total_episodes = int(self.config["training"]["episodes"])
        for episode in range(total_episodes):
            print(f"Starting episode {episode + 1}/{total_episodes}", flush=True)
            # Fix 1: reset per-episode state so reward tracks actual policy improvement
            observations = self.env.reset()
            self.prev_queue = {node: 0.0 for node in self.node_ids}  # reset across episodes
            episode_reward = 0.0
            steps_this_episode = 0
            for _ in range(int(self.config["env"]["max_steps_per_episode"]) // self.config["env"].get("action_interval", 10)):
                augmented, contexts, civic_vectors = self._augment(observations, self.env.step_count)
                legal = self._legal_map()
                self._ensure_models(augmented.shape[1], self._action_dim_from_legal(legal))
                state_t = torch.tensor(augmented, dtype=torch.float32, device=self.device)
                adjacency = self._adjacency()
                q_values = self.gat(state_t, adjacency)
                eps = max(
                    self.config["training"]["epsilon_end"],
                    self.config["training"]["epsilon_start"]
                    - episode / max(1, self.config["training"]["epsilon_decay_episodes"]),
                )
                action_list = GATDQN.select_actions(q_values.detach().cpu(), [legal[n] for n in self.node_ids], eps)
                rl_actions = {node: action_list[idx] for idx, node in enumerate(self.node_ids)}
                messages, risk_scores, prompt_contexts = self._score_nodes(
                    observations,
                    augmented,
                    contexts,
                    civic_vectors,
                    rl_actions,
                    legal,
                    q_values,
                    adjacency,
                    wm_loss_value,
                )
                selected = (
                    list(self.node_ids)
                    if self.flags["uniform_llm"]
                    else InterventionGate.select_top_k(risk_scores, self.config["safegat"]["K_budget"])
                )
                llm_decisions = self.get_event_loop().run_until_complete(
                    self._maybe_llm(selected, rl_actions, legal, prompt_contexts, episode)
                )
                final_actions = {}
                for node in self.node_ids:
                    candidate = llm_decisions.get(node).final_phase if node in llm_decisions else rl_actions[node]
                    if self.flags["use_safety_projection"]:
                        projected, _, _ = self.projector.project(
                            candidate,
                            legal[node],
                            current_phase=self.env.get_current_phase(node),
                            elapsed_green=self.env.get_phase_duration_elapsed(node),
                            junction_id=node,
                        )
                    else:
                        projected = candidate if candidate in legal[node] else legal[node][0]
                    final_actions[node] = projected
                next_obs, rewards, dones, info = self.env.step(final_actions)
                shaped_rewards = self._shape_rewards(next_obs, contexts) if self.flags["use_shaped_reward"] else rewards
                episode_reward += float(np.mean(list(shaped_rewards.values())))
                steps_this_episode += 1
                next_augmented, _, _ = self._augment(next_obs, self.env.step_count)
                self.real_buffer.append(
                    Transition(
                        state=augmented,
                        action=np.asarray([final_actions[n] for n in self.node_ids], dtype=np.int64),
                        reward=np.asarray([shaped_rewards[n] for n in self.node_ids], dtype=np.float32),
                        next_state=next_augmented,
                        done=np.asarray([dones[n] for n in self.node_ids], dtype=np.float32),
                        meta={
                            "messages": {k: v.to_vector().tolist() for k, v in messages.items()},
                            "info": info,
                            "sim_step": self.env.step_count,
                        },
                    )
                )
                if len(self.real_buffer) >= self.config["training"]["learning_start"]:
                    wm_loss_value = self._learn(total_steps, wm_loss_value)
                observations = next_obs
                total_steps += 1
                if all(dones.values()):
                    break
            # Fix 1: report mean per-step reward so improvement is visible across episodes
            mean_reward_per_step = episode_reward / max(1, steps_this_episode)
            metrics = {
                "episode": episode,
                "episode_reward": episode_reward,
                "mean_reward_per_step": mean_reward_per_step,
                "steps_this_episode": steps_this_episode,
                "wm_loss_mean": wm_loss_value,
                "epsilon": max(
                    self.config["training"]["epsilon_end"],
                    self.config["training"]["epsilon_start"]
                    - episode / max(1, self.config["training"]["epsilon_decay_episodes"]),
                ),
            }
            metrics_history.append(metrics)
            print(
                f"Finished episode {episode + 1}/{total_episodes}: "
                f"mean_reward/step={mean_reward_per_step:.4f}, total_reward={episode_reward:.3f}, "
                f"steps={steps_this_episode}, wm_loss={wm_loss_value:.6f}, total_steps={total_steps}",
                flush=True,
            )
            if episode % int(self.config["training"]["save_freq_episodes"]) == 0:
                self._save_checkpoint(episode, total_steps, metrics_history)
        self.env.close()
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
            "episodes": len(metrics_history),
            "last": metrics_history[-1] if metrics_history else {},
        }

    def _alternative_actions(
        self,
        node: str,
        rl_actions: dict[str, int],
        legal: dict[str, list[int]],
        q_values: torch.Tensor,
    ) -> dict[str, int]:
        actions = dict(rl_actions)
        idx = self.node_to_idx[node]
        legal_phases = [phase for phase in legal[node] if phase < q_values.shape[1]]
        alternatives = [phase for phase in legal_phases if phase != rl_actions[node]]
        if alternatives:
            best = max(alternatives, key=lambda phase: float(q_values[idx, phase].detach().cpu()))
        else:
            best = rl_actions[node]
        actions[node] = int(best)
        return actions

    def _rollout_summary(
        self,
        augmented: np.ndarray,
        actions_by_node: dict[str, int],
        messages: dict[str, IntentMessage],
        adjacency: torch.Tensor,
        node: str,
        ev_eta_to_i: float,
    ) -> RolloutSummary:
        queue = float(np.mean(augmented[self.node_to_idx[node], : min(8, augmented.shape[1])]))
        if not self.flags["use_predgat"]:
            return RolloutSummary([queue], [False], True, True, 0.0, 0.0, 0.0)
        state_t = torch.tensor(augmented, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor([actions_by_node[n] for n in self.node_ids], dtype=torch.long, device=self.device)
        intent_edges = torch.tensor(build_intent_edges(self.node_ids, messages), dtype=torch.float32, device=self.device)
        tau = torch.tensor(temporal_embedding(float(self.env.step_count)), dtype=torch.float32, device=self.device)
        rollout = WorldModelRollout(
            self.world_model,
            q_max=self.config["env"].get("q_max", 30.0),
            kappa=self.config["predgat"].get("kappa", 0.85),
            queue_index=0,
            ped_index=min(1, augmented.shape[1] - 1),
            transit_index=min(2, augmented.shape[1] - 1),
        )
        with torch.no_grad():
            return rollout.rollout(
                state_t,
                actions_t,
                intent_edges,
                adjacency,
                tau,
                self.node_to_idx[node],
                K=int(self.config["model"].get("K_rollout", 5)),
                t_arrival_i=ev_eta_to_i,
            )

    @staticmethod
    def _wm_confidence(variance: float) -> str:
        if variance < 0.05:
            return "high"
        if variance < 0.25:
            return "moderate"
        return "low"

    def _score_nodes(
        self,
        observations: dict[str, np.ndarray],
        augmented: np.ndarray,
        contexts: dict[str, Any],
        civic_vectors: dict[str, np.ndarray],
        rl_actions: dict[str, int],
        legal: dict[str, list[int]],
        q_values: torch.Tensor,
        adjacency: torch.Tensor,
        wm_loss: float = 1.0,
    ) -> tuple[dict[str, IntentMessage], dict[str, float], dict[str, dict[str, Any]]]:
        messages = {}
        risks = {}
        prompt_contexts = {}
        flags_by_node = {}
        base_by_node = {}
        confidence_by_node = {}
        for node in self.node_ids:
            idx = self.node_to_idx[node]
            flags = self.anomaly.update(node, observations[node], contexts[node])
            p_vec = civic_vectors[node]
            ev = contexts[node].get("ev_context", {})
            queue = float(np.mean(observations[node][: min(8, observations[node].size)]))
            base = self.gate.base_risk(0.0, flags.score, queue, 0.0, float(flags.spillback), p_vec, float(ev.get("ev_eta_to_i", float("inf"))))
            confidence = float(torch.topk(q_values[idx], min(2, q_values.shape[1])).values.diff().abs().sum().detach().cpu())
            ev_vec = emergency_vector(ev, self.config["env"].get("action_interval", 10))
            messages[node] = IntentMessage(rl_actions[node], base, flags.score, ev_vec, p_vec, confidence)
            flags_by_node[node] = flags
            base_by_node[node] = base
            confidence_by_node[node] = confidence
        for node in self.node_ids:
            idx = self.node_to_idx[node]
            flags = flags_by_node[node]
            p_vec = civic_vectors[node]
            ev = contexts[node].get("ev_context", {})
            ev_eta = float(ev.get("ev_eta_to_i", float("inf")))
            queue = float(np.mean(observations[node][: min(8, observations[node].size)]))
            base = base_by_node[node]
            alt_actions = self._alternative_actions(node, rl_actions, legal, q_values)
            rl_summary = self._rollout_summary(augmented, rl_actions, messages, adjacency, node, ev_eta)
            alt_summary = self._rollout_summary(augmented, alt_actions, messages, adjacency, node, ev_eta)
            # Fix 2a: only trust WM rollout once it is sufficiently trained
            wm_ready = wm_loss < float(self.config["training"].get("wm_loss_threshold", 0.05))
            pred = (
                self.pred_risk.compute(
                    base,
                    rl_summary.variance,
                    rl_summary.q_hat_trajectory,
                    rl_summary.corridor_clear_rl,
                    rl_summary.w_hat_ped_tK,
                    rl_summary.dev_hat_tK,
                    p_vec,
                )
                if (self.flags["use_predgat"] and wm_ready)
                else base
            )
            confidence = confidence_by_node[node]
            # Fix 2b: always carry real risk score regardless of LLM flag;
            # the LLM flag only controls whether _maybe_llm is called, not whether
            # the risk gate distinguishes variants.
            risks[node] = pred
            prompt_contexts[node] = {
                "intersection_id": node,
                "legal_phases": legal[node],
                "current_phase": self.env.get_current_phase(node),
                "rl_proposed_phase": rl_actions[node],
                "alternative_phase": alt_actions[node],
                "queue_lengths": observations[node][:8].tolist(),
                "waiting_times": observations[node][8:16].tolist(),
                "occupancy": observations[node][16:24].tolist(),
                "neighbor_occupancy": [],
                "q_values": q_values[idx].detach().cpu().tolist(),
                "confidence_margin": confidence,
                "anomaly_flags": flags.as_dict(),
                "risk_score_base": base,
                "predicted_queue_rl": rl_summary.q_hat_trajectory,
                "spillback_rl": rl_summary.spillback_flags,
                "predicted_corridor_clear_rl": rl_summary.corridor_clear_rl,
                "predicted_ped_wait_rl": rl_summary.w_hat_ped_tK,
                "predicted_deviation_rl": rl_summary.dev_hat_tK,
                "predicted_queue_alt": alt_summary.q_hat_trajectory,
                "spillback_alt": alt_summary.spillback_flags,
                "predicted_corridor_clear_alt": alt_summary.corridor_clear_alt,
                "predicted_ped_wait_alt": alt_summary.w_hat_ped_tK,
                "predicted_deviation_alt": alt_summary.dev_hat_tK,
                "wm_variance": rl_summary.variance,
                "wm_confidence": self._wm_confidence(rl_summary.variance),
                "ev_active": ev.get("ev_active", False),
                "ev_type": ev.get("ev_type", "none"),
                "ev_eta_to_i": ev.get("ev_eta_to_i", float("inf")),
                "ev_on_route": node in set(ev.get("ev_planned_route", [])),
                "ev_urgency": ev.get("ev_urgency", 0.0),
                "P_i_t": p_vec.tolist(),
                "active_events": contexts[node].get("event_context", {}).get("active_events", []),
                "nearby_incidents": contexts[node].get("incident_context", {}).get("nearby_incidents", []),
                "tau_t": temporal_embedding(float(self.env.step_count)).tolist(),
                "time_description": "simulation time",
                "risk_score_pred": pred,
                "trigger_reason": "uniform_llm" if self.flags["uniform_llm"] else "risk_top_k",
                "predicted_overflow_rl": any(rl_summary.spillback_flags),
                "K": int(self.config["model"].get("K_rollout", 5)),
            }
        return messages, risks, prompt_contexts

    def _shape_rewards(self, observations: dict[str, np.ndarray], contexts: dict[str, Any]) -> dict[str, float]:
        shaped = {}
        for node, obs in observations.items():
            queues = obs[: min(8, obs.size)]
            reward, _ = self.reward_fn.compute(queues, self.prev_queue.get(node, 0.0), contexts.get(node, {"junction_id": node}))
            self.prev_queue[node] = float(np.mean(queues)) if len(queues) else 0.0
            shaped[node] = reward
        return shaped

    def _learn(self, total_steps: int, wm_loss_value: float) -> float:
        batch_size = int(self.config["training"]["batch_size"])
        beta_real = self._beta_real(total_steps, wm_loss_value)
        real_count = max(1, int(batch_size * beta_real))
        imagined_count = max(0, batch_size - real_count)
        batch = self.real_buffer.sample(real_count) + self.imagine_buffer.sample(imagined_count)
        if not batch:
            return wm_loss_value
        adjacency = self._adjacency()
        pred_values = []
        target_values = []
        td_errors = []
        for transition in batch:
            states = torch.tensor(transition.state, dtype=torch.float32, device=self.device)
            next_states = torch.tensor(transition.next_state, dtype=torch.float32, device=self.device)
            actions = torch.tensor(transition.action, dtype=torch.long, device=self.device)
            rewards = torch.tensor(transition.reward, dtype=torch.float32, device=self.device)
            dones = torch.tensor(transition.done, dtype=torch.float32, device=self.device)
            q = self.gat(states, adjacency)
            pred_q = q.gather(-1, actions.clamp(0, q.shape[1] - 1).view(-1, 1)).squeeze(-1)
            pred_values.append(pred_q)
            with torch.no_grad():
                next_online = self.gat(next_states, adjacency)
                next_target = self.target_gat(next_states, adjacency)
                tgt = GATDQN.double_dqn_targets(rewards, next_online, next_target, dones, self.config["training"]["gamma"])
                target_values.append(tgt)
                td_errors.append(float((pred_q.detach() - tgt).abs().mean().item()))
        pred = torch.cat(pred_values)
        target = torch.cat(target_values)
        loss = F.mse_loss(pred, target)
        self.gat_optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.gat.parameters(), max_norm=10.0)
        self.gat_optimizer.step()
        if total_steps % int(self.config["training"]["target_update_freq"]) == 0:
            self.target_gat.load_state_dict(self.gat.state_dict())
        # Fix 2a: train world model every step (not every N steps) so PredGAT
        # risk scores diverge from CityGAT-only scores as early as possible.
        wm_loss = self._learn_world_model()
        return float(wm_loss.detach().cpu().item())

    def _learn_world_model(self) -> torch.Tensor:
        if len(self.real_buffer) == 0:
            return torch.tensor(1.0, device=self.device)
        losses = []
        for model, optimizer in zip(self.world_model.models, self.wm_optimizers):
            batch = self.real_buffer.sample(min(self.config["training"]["batch_size"], len(self.real_buffer)))
            member_losses = []
            adjacency = self._adjacency()
            for transition in batch:
                states = torch.tensor(transition.state, dtype=torch.float32, device=self.device)
                targets = torch.tensor(transition.next_state, dtype=torch.float32, device=self.device)
                actions = torch.tensor(transition.action, dtype=torch.long, device=self.device)
                intent = self._intent_edges_from_meta(transition.meta, int(model.edge_encoder.in_features))
                tau = torch.tensor(
                    temporal_embedding(float(transition.meta.get("sim_step", 0.0))),
                    dtype=torch.float32,
                    device=self.device,
                )
                pred = model(states, actions, intent, adjacency, tau)
                member_losses.append(nn.functional.mse_loss(pred, targets))
            loss = torch.stack(member_losses).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean()

    def _intent_edges_from_meta(self, meta: dict[str, Any], edge_dim: int) -> torch.Tensor:
        """Rebuild graph edge intent tensor stored with a transition."""

        edges = np.zeros((len(self.node_ids), len(self.node_ids), edge_dim), dtype=np.float32)
        messages = meta.get("messages", {}) if isinstance(meta, dict) else {}
        for dst_idx, _ in enumerate(self.node_ids):
            for src_idx, src in enumerate(self.node_ids):
                message = np.asarray(messages.get(src, []), dtype=np.float32).reshape(-1)
                width = min(edge_dim - 1, message.size)
                if width > 0:
                    edges[dst_idx, src_idx, :width] = message[:width]
                edges[dst_idx, src_idx, -1] = 1.0
        return torch.tensor(edges, dtype=torch.float32, device=self.device)

    def _save_checkpoint(self, episode: int, total_steps: int, metrics_history: list[dict[str, Any]]) -> None:
        path = self.checkpoint_dir / f"ep{episode:04d}.pt"
        payload = {
            "gat_dqn_state": self.gat.state_dict(),
            "target_net_state": self.target_gat.state_dict(),
            "world_model_states": [m.state_dict() for m in self.world_model.models],
            "optimizer_gat_state": self.gat_optimizer.state_dict(),
            "optimizer_wm_states": [opt.state_dict() for opt in self.wm_optimizers],
            "episode": episode,
            "step": total_steps,
            "config": self.config,
            "metrics_history": metrics_history,
        }
        torch.save(payload, path)
