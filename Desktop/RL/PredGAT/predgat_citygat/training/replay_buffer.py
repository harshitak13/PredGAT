"""Replay buffer for real transitions.

Fix 5: Implements Prioritised Experience Replay (PER) using a sum-tree so that
high-TD-error transitions are replayed more frequently.  This dramatically
accelerates early learning and makes episode rewards visibly improve over time.

The original uniform :class:`ReplayBuffer` is preserved as a fallback via
the ``prioritised=False`` constructor argument.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Transition:
    """Single stored transition using post-projection executed action."""

    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_state: np.ndarray
    done: np.ndarray
    meta: dict[str, Any]


class _SumTree:
    """Binary sum-tree for O(log N) weighted sampling.

    Uses standard 1-based indexing:
    - Root is at index 1 (index 0 is unused).
    - For node at index ``i``: left child = ``2i``, right child = ``2i+1``.
    - Leaves occupy indices ``capacity`` to ``2*capacity - 1``.
    - ``data_idx = leaf_idx - capacity``.

    Args:
        capacity: Maximum number of leaves (transitions).
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        # Size 2*capacity; index 0 unused, root at 1, leaves at capacity..2*capacity-1
        self._tree = np.zeros(2 * capacity, dtype=np.float64)
        self._data: list[Any] = [None] * capacity
        self._write_idx = 0
        self._n_entries = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _propagate(self, idx: int, change: float) -> None:
        """Propagate a priority change from leaf up to the root."""
        parent = idx >> 1  # parent = idx // 2 in 1-based tree
        self._tree[parent] += change
        if parent > 1:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        """Recursively find the leaf whose cumulative priority bracket contains ``s``."""
        left = idx << 1  # 2 * idx
        if left >= len(self._tree):  # idx is already a leaf
            return idx
        right = left + 1
        if s <= self._tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self._tree[left])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def total_priority(self) -> float:
        return float(self._tree[1])  # root is at index 1

    def add(self, priority: float, data: Any) -> None:
        """Insert a new transition with the given priority."""
        leaf_idx = self._write_idx + self.capacity  # leaves: capacity..2*capacity-1
        self._data[self._write_idx] = data
        self.update(leaf_idx, priority)
        self._write_idx = (self._write_idx + 1) % self.capacity
        self._n_entries = min(self._n_entries + 1, self.capacity)

    def update(self, leaf_idx: int, priority: float) -> None:
        """Update the priority of an existing leaf and propagate the change."""
        change = priority - self._tree[leaf_idx]
        self._tree[leaf_idx] = priority
        self._propagate(leaf_idx, change)

    def get(self, s: float) -> tuple[int, float, Any]:
        """Sample by cumulative priority ``s``.

        ``s`` is clamped to ``[0, total_priority)`` to prevent boundary
        over-runs when floating-point rounding pushes ``s`` exactly to the
        total.
        """
        s = float(np.clip(s, 0.0, self.total_priority - 1e-8))
        leaf_idx = self._retrieve(1, s)  # always start from root (index 1)
        data_idx = leaf_idx - self.capacity
        return leaf_idx, float(self._tree[leaf_idx]), self._data[data_idx]

    def __len__(self) -> int:
        return self._n_entries


class ReplayBuffer:
    """Fixed-size transition buffer with optional Prioritised Experience Replay.

    Args:
        capacity: Maximum number of transitions.
        seed: Random seed.
        prioritised: If ``True`` (default) use PER sum-tree sampling.
        alpha: PER priority exponent (0 = uniform, 1 = full priority).
        beta_start: Importance-sampling correction exponent at step 0.
        beta_end: IS exponent at end of training (annealed linearly).
        epsilon: Small constant added to priorities to avoid zero probability.
    """

    def __init__(
        self,
        capacity: int = 50_000,
        seed: int = 42,
        prioritised: bool = True,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        epsilon: float = 1e-6,
    ) -> None:
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.prioritised = prioritised
        self.alpha = alpha
        self.beta = beta_start
        self.beta_end = beta_end
        self.epsilon = epsilon
        self._max_priority = 1.0

        if prioritised:
            self._tree = _SumTree(capacity)
        else:
            self.data: deque[Transition] = deque(maxlen=capacity)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(self, transition: Transition) -> None:
        """Append a transition with maximum current priority (new = important).

        Args:
            transition: Transition object.
        """
        if self.prioritised:
            priority = self._max_priority ** self.alpha
            self._tree.add(priority, transition)
        else:
            self.data.append(transition)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def sample(self, batch_size: int) -> list[Transition]:
        """Sample transitions.

        For prioritised buffers returns proportional-priority samples.
        For uniform buffers returns a simple random sample.

        Args:
            batch_size: Desired batch size.

        Returns:
            Sampled transitions.
        """
        if not self.prioritised:
            batch_size = min(batch_size, len(self.data))
            return self.rng.sample(list(self.data), batch_size)

        n = len(self._tree)
        if n == 0:
            return []
        batch_size = min(batch_size, n)
        segment = self._tree.total_priority / batch_size
        transitions: list[Transition] = []
        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            s = float(self.np_rng.uniform(lo, hi))
            _, priority, data = self._tree.get(s)
            if data is not None:
                transitions.append(data)
        return transitions

    def update_priorities(self, leaf_indices: list[int], td_errors: list[float]) -> None:
        """Update priorities after computing TD errors.

        Args:
            leaf_indices: Leaf indices returned by the sum-tree.
            td_errors: Absolute TD errors for each sampled transition.
        """
        if not self.prioritised:
            return
        for idx, err in zip(leaf_indices, td_errors):
            priority = (abs(err) + self.epsilon) ** self.alpha
            self._max_priority = max(self._max_priority, priority)
            self._tree.update(idx, priority)

    def anneal_beta(self, step: int, total_steps: int) -> None:
        """Linearly anneal the IS-correction exponent beta.

        Args:
            step: Current training step.
            total_steps: Total planned training steps.
        """
        frac = min(step / max(total_steps, 1), 1.0)
        self.beta = self.beta + frac * (self.beta_end - self.beta)

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return buffer length."""
        if self.prioritised:
            return len(self._tree)
        return len(self.data)
