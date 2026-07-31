"""K-step rollout summaries from the world-model ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from models.world_model import WorldModelEnsemble


@dataclass
class RolloutSummary:
    """PredGAT rollout outputs for one action proposal."""

    q_hat_trajectory: list[float]
    spillback_flags: list[bool]
    corridor_clear_rl: bool
    corridor_clear_alt: bool
    w_hat_ped_tK: float
    dev_hat_tK: float
    variance: float


class WorldModelRollout:
    """Runs K-step predictive rollouts.

    Args:
        world_model: World model ensemble.
        q_max: Queue maximum.
        kappa: Spillback threshold fraction.
        queue_index: State index representing queue magnitude.
        ped_index: State index representing pedestrian wait.
        transit_index: State index representing transit deviation.
    """

    def __init__(
        self,
        world_model: WorldModelEnsemble,
        q_max: float = 30.0,
        kappa: float = 0.85,
        queue_index: int = 0,
        ped_index: int = 1,
        transit_index: int = 2,
    ) -> None:
        self.world_model = world_model
        self.q_max = q_max
        self.kappa = kappa
        self.queue_index = queue_index
        self.ped_index = ped_index
        self.transit_index = transit_index

    def rollout(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        intent_edges: torch.Tensor,
        adjacency: torch.Tensor,
        tau_t: torch.Tensor,
        node_index: int,
        K: int = 5,
        policy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        t_arrival_i: float = float("inf"),
    ) -> RolloutSummary:
        """Roll out K steps and summarize predicted queues and scenario values.

        Args:
            states: Initial node states.
            actions: Initial actions.
            intent_edges: Edge intent tensor.
            adjacency: Adjacency matrix.
            tau_t: Temporal embedding.
            node_index: Node to summarize.
            K: Rollout horizon.
            policy_fn: Optional action function for later rollout steps.
            t_arrival_i: EV arrival horizon in seconds.

        Returns:
            Rollout summary dataclass.
        """

        current_states = states
        current_actions = actions
        q_hat_trajectory: list[float] = []
        variance_values: list[float] = []
        for _ in range(max(1, K)):
            mean, variance = self.world_model(current_states, current_actions, intent_edges, adjacency, tau_t)
            current_states = torch.nan_to_num(mean, nan=0.0)
            variance_values.append(float(variance[node_index].detach().cpu().item()))
            q_hat_trajectory.append(float(current_states[node_index, self.queue_index].detach().cpu().item()))
            if policy_fn is not None:
                current_actions = policy_fn(current_states).long()
        spillback_flags = [q > self.kappa * self.q_max for q in q_hat_trajectory]
        cleared_step = next((idx + 1 for idx, q in enumerate(q_hat_trajectory) if q < 0.2 * self.q_max), K + 1)
        corridor_clear = float(cleared_step * 10) <= t_arrival_i if np.isfinite(t_arrival_i) else True
        return RolloutSummary(
            q_hat_trajectory=q_hat_trajectory,
            spillback_flags=spillback_flags,
            corridor_clear_rl=bool(corridor_clear),
            corridor_clear_alt=bool(corridor_clear),
            w_hat_ped_tK=float(current_states[node_index, self.ped_index].detach().cpu().item()),
            dev_hat_tK=float(current_states[node_index, self.transit_index].detach().cpu().item()),
            variance=float(np.mean(variance_values)),
        )
