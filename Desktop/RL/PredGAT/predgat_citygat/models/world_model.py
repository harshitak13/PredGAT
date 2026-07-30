"""Ensemble world model for PredGAT predictive rollout."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class GraphWorldModel(nn.Module):
    """FiLM-conditioned message-passing world model.

    Args:
        state_dim: Node state dimension.
        action_dim: Number of possible actions.
        intent_dim: Encoded neighbor intent dimension.
        tau_dim: Temporal embedding dimension.
        hidden_dim: Hidden dimension.
        layers: Number of MLP layers after message aggregation.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        intent_dim: int,
        tau_dim: int = 7,
        hidden_dim: int = 128,
        layers: int = 3,
    ) -> None:
        super().__init__()
        self.action_embedding = nn.Embedding(action_dim, min(16, max(4, action_dim * 2)))
        action_emb_dim = self.action_embedding.embedding_dim
        self.edge_encoder = nn.Linear(intent_dim + 1, hidden_dim)
        self.node_encoder = nn.Linear(state_dim + action_emb_dim, hidden_dim)
        self.film = nn.Linear(tau_dim, hidden_dim * 2)
        blocks: list[nn.Module] = []
        for _ in range(max(1, layers - 1)):
            blocks.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        self.blocks = nn.Sequential(*blocks)
        self.output = nn.Linear(hidden_dim, state_dim)

    def forward(
        self,
        s_i_t: torch.Tensor,
        a_i_t: torch.Tensor,
        intent_edges: torch.Tensor,
        adjacency: torch.Tensor,
        tau_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the next state for all nodes.

        Args:
            s_i_t: Current node states ``[N, state_dim]``.
            a_i_t: Current node actions ``[N]``.
            intent_edges: Pairwise edge features ``[N, N, intent_dim + 1]``.
            adjacency: Binary adjacency matrix ``[N, N]``.
            tau_t: Temporal features, either ``[tau_dim]`` or ``[N, tau_dim]``.

        Returns:
            Predicted next node states ``[N, state_dim]``.
        """

        adjacency = adjacency.to(device=s_i_t.device, dtype=s_i_t.dtype)
        action_emb = self.action_embedding(a_i_t.long().clamp_min(0))
        node_h = self.node_encoder(torch.cat([s_i_t, action_emb], dim=-1))
        edge_h = F.relu(self.edge_encoder(intent_edges.to(s_i_t.device)))
        denom = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
        msg = (edge_h * adjacency.unsqueeze(-1)).sum(dim=1) / denom
        h = node_h + msg
        tau = tau_t.to(s_i_t.device)
        if tau.ndim == 1:
            tau = tau.unsqueeze(0).expand(s_i_t.shape[0], -1)
        gamma, beta = self.film(tau).chunk(2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma)) + beta
        h = self.blocks(F.relu(h))
        delta = self.output(h)
        prediction = s_i_t + delta
        if torch.isnan(prediction).any():
            return s_i_t
        return prediction


class WorldModelEnsemble(nn.Module):
    """Five-member independent world-model ensemble.

    Args:
        state_dim: Node state dimension.
        action_dim: Number of actions.
        intent_dim: Neighbor intent feature dimension.
        tau_dim: Temporal embedding dimension.
        ensemble_size: Number of independent models.
        hidden_dim: Hidden dimension.
        layers: Model depth.
        seed: Base seed for deterministic member initialization.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        intent_dim: int,
        tau_dim: int = 7,
        ensemble_size: int = 5,
        hidden_dim: int = 128,
        layers: int = 3,
        seed: int = 42,
    ) -> None:
        super().__init__()
        models = []
        cpu_state = torch.random.get_rng_state()
        for member_index in range(ensemble_size):
            torch.manual_seed(seed + member_index)
            models.append(GraphWorldModel(state_dim, action_dim, intent_dim, tau_dim, hidden_dim, layers))
        torch.random.set_rng_state(cpu_state)
        self.models = nn.ModuleList(models)

    def predict_members(
        self,
        s_i_t: torch.Tensor,
        a_i_t: torch.Tensor,
        intent_edges: torch.Tensor,
        adjacency: torch.Tensor,
        tau_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return all member predictions.

        Args:
            s_i_t: Current state tensor.
            a_i_t: Action tensor.
            intent_edges: Edge intent features.
            adjacency: Neighbor matrix.
            tau_t: Temporal embedding.

        Returns:
            Tensor ``[E, N, state_dim]``.
        """

        predictions = [model(s_i_t, a_i_t, intent_edges, adjacency, tau_t) for model in self.models]
        return torch.stack(predictions, dim=0)

    def forward(
        self,
        s_i_t: torch.Tensor,
        a_i_t: torch.Tensor,
        intent_edges: torch.Tensor,
        adjacency: torch.Tensor,
        tau_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ensemble mean and scalar variance per node.

        Args:
            s_i_t: Current state tensor.
            a_i_t: Action tensor.
            intent_edges: Edge intent features.
            adjacency: Neighbor matrix.
            tau_t: Temporal embedding.

        Returns:
            ``(mean_prediction, Var_WM)`` using the requested ensemble formula.
        """

        members = self.predict_members(s_i_t, a_i_t, intent_edges, adjacency, tau_t)
        s_bar_hat_i_t1 = members.mean(dim=0)
        Var_WM = ((members - s_bar_hat_i_t1.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)
        return s_bar_hat_i_t1, Var_WM

    def train_member_losses(
        self,
        batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Compute independent member MSE losses on separately sampled batches.

        Args:
            batches: One batch tuple per ensemble member.

        Returns:
            MSE loss for each model.
        """

        losses: list[torch.Tensor] = []
        for model, batch in zip(self.models, batches):
            states, actions, intent_edges, adjacency, tau, targets = batch
            pred = model(states, actions, intent_edges, adjacency, tau)
            losses.append(F.mse_loss(pred, targets))
        return losses
