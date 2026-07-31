"""Intent message broadcast utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass
class IntentMessage:
    """PredGAT message ``m_i_t`` broadcast to neighbors."""

    a_RL_i_t: int
    rho_i_t: float
    A_i_t: float
    EV_i_t: Sequence[float]
    P_i_t: Sequence[float]
    c_i_t: float

    def to_vector(self) -> np.ndarray:
        """Return a flat numeric message vector."""

        return np.asarray(
            [self.a_RL_i_t, self.rho_i_t, self.A_i_t, *self.EV_i_t, *self.P_i_t, self.c_i_t],
            dtype=np.float32,
        )


def build_intent_edges(
    node_ids: Sequence[str],
    messages: Mapping[str, IntentMessage],
    capacity: Mapping[tuple[str, str], float] | None = None,
) -> np.ndarray:
    """Create pairwise edge inputs from neighbor intent messages plus capacity.

    Args:
        node_ids: Ordered node IDs.
        messages: Intent messages keyed by sender ID.
        capacity: Optional road capacity scalar keyed by ``(src, dst)``.

    Returns:
        Edge feature tensor ``[N, N, intent_dim + 1]``.
    """

    capacity = capacity or {}
    dim = len(next(iter(messages.values())).to_vector()) if messages else 1
    edges = np.zeros((len(node_ids), len(node_ids), dim + 1), dtype=np.float32)
    for dst_idx, dst in enumerate(node_ids):
        for src_idx, src in enumerate(node_ids):
            message = messages.get(src)
            if message is not None:
                edges[dst_idx, src_idx, :-1] = message.to_vector()
            edges[dst_idx, src_idx, -1] = float(capacity.get((src, dst), 1.0))
    return edges
