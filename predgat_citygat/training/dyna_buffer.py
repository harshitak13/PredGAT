"""Dyna-style imagined transition buffer."""

from __future__ import annotations

from .replay_buffer import ReplayBuffer


class DynaBuffer(ReplayBuffer):
    """Replay buffer dedicated to imagined transitions."""
