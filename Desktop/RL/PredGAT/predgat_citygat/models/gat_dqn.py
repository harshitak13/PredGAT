"""GAT-DQN backbone used by all ablation variants."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


class DenseGATLayer(nn.Module):
    """Dense graph attention layer implementing the specified attention equations.

    Args:
        input_dim: Per-node input dimension.
        hidden_dim: Per-head hidden dimension.
        heads: Number of attention heads.
    """

    def __init__(self, input_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.W_m = nn.Parameter(torch.empty(heads, input_dim, hidden_dim))
        self.a_m = nn.Parameter(torch.empty(heads, hidden_dim * 2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize learnable attention weights."""

        nn.init.xavier_uniform_(self.W_m)
        nn.init.xavier_uniform_(self.a_m)

    def forward(self, x_i_t: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """Compute multi-head node embeddings.

        Args:
            x_i_t: Node features with shape ``[N, input_dim]``.
            adjacency: Binary directed adjacency matrix ``[N, N]``.

        Returns:
            Concatenated embeddings with shape ``[N, heads * hidden_dim]``.
        """

        n_nodes = x_i_t.shape[0]
        adjacency = adjacency.to(device=x_i_t.device, dtype=torch.bool)
        eye = torch.eye(n_nodes, dtype=torch.bool, device=x_i_t.device)
        neighbor_mask = adjacency | eye
        outputs = []
        for m in range(self.heads):
            Wh = x_i_t @ self.W_m[m]
            left = Wh.unsqueeze(1).expand(n_nodes, n_nodes, self.hidden_dim)
            right = Wh.unsqueeze(0).expand(n_nodes, n_nodes, self.hidden_dim)
            score_input = torch.cat([left, right], dim=-1)
            e_m_ij = F.leaky_relu(torch.einsum("ijh,h->ij", score_input, self.a_m[m]), 0.2)
            e_m_ij = e_m_ij.masked_fill(~neighbor_mask, torch.finfo(e_m_ij.dtype).min)
            alpha_m_ij = torch.softmax(e_m_ij, dim=1)
            h = torch.matmul(alpha_m_ij, Wh)
            outputs.append(F.elu(h))
        return torch.cat(outputs, dim=-1)


class GATDQN(nn.Module):
    """Graph-attention DQN that returns one Q-value per legal signal phase.

    Args:
        input_dim: Augmented node feature dimension.
        action_dim: Maximum phase/action count.
        hidden_dim: Hidden units per attention head.
        heads: Number of attention heads.
        layers: Number of dense GAT layers.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        super().__init__()
        gat_layers: list[DenseGATLayer] = []
        dim = input_dim
        for _ in range(max(1, layers)):
            gat_layers.append(DenseGATLayer(dim, hidden_dim, heads))
            dim = hidden_dim * heads
        self.gat_layers = nn.ModuleList(gat_layers)
        self.q_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x_i_t_aug: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for every node.

        Args:
            x_i_t_aug: Augmented node features ``[N, input_dim]``.
            adjacency: Directed neighbor matrix ``[N, N]``.

        Returns:
            Q-values ``[N, action_dim]``.
        """

        h = x_i_t_aug
        for layer in self.gat_layers:
            h = layer(h, adjacency)
        return self.q_mlp(h)

    @staticmethod
    def select_actions(
        q_values: torch.Tensor,
        legal_phases: Iterable[Iterable[int]],
        epsilon: float = 0.0,
    ) -> list[int]:
        """Select epsilon-greedy legal actions.

        Args:
            q_values: Q tensor with shape ``[N, action_dim]``.
            legal_phases: Legal action IDs per node.
            epsilon: Exploration probability.

        Returns:
            Selected phase per node.
        """

        actions: list[int] = []
        for i, phases_iter in enumerate(legal_phases):
            phases = list(phases_iter) or [0]
            if torch.rand(()) < epsilon:
                idx = int(torch.randint(0, len(phases), ()).item())
                actions.append(int(phases[idx]))
                continue
            legal_q = q_values[i, phases]
            actions.append(int(phases[int(torch.argmax(legal_q).item())]))
        return actions

    @staticmethod
    def double_dqn_targets(
        rewards: torch.Tensor,
        next_q_online: torch.Tensor,
        next_q_target: torch.Tensor,
        dones: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        """Compute ``y = r + gamma * Q_target(s', argmax Q_online(s'))``.

        Args:
            rewards: Reward tensor.
            next_q_online: Online network next-state Q-values.
            next_q_target: Target network next-state Q-values.
            dones: Terminal flags.
            gamma: Discount factor.

        Returns:
            Double-DQN target tensor.
        """

        next_actions = torch.argmax(next_q_online, dim=-1, keepdim=True)
        next_values = next_q_target.gather(-1, next_actions).squeeze(-1)
        return rewards + gamma * next_values * (1.0 - dones.float())
