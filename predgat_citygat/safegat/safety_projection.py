"""Final SafeGAT action projection."""

from __future__ import annotations

import logging
from typing import Callable, Iterable

LOGGER = logging.getLogger(__name__)


class SafetyProjection:
    """Projects all actions into the safe feasible set.

    Args:
        g_min: Minimum green time before phase changes.
        transition_allowed: Optional predicate ``T_i(p_i_t, a)``. If omitted,
            actions must stay on the current legal phase or move forward through
            the legal phase ring by at most ``max_phase_skip`` positions.
        yellow_time: Extra clearance time included in the hold constraint.
        max_phase_skip: Maximum forward phase-ring movement per decision.
    """

    def __init__(
        self,
        g_min: int = 10,
        transition_allowed: Callable[[int, int], bool] | None = None,
        yellow_time: int = 0,
        max_phase_skip: int = 1,
    ) -> None:
        self.g_min = g_min
        self.transition_allowed = transition_allowed
        self.yellow_time = yellow_time
        self.max_phase_skip = max(1, int(max_phase_skip))

    def _default_transition_allowed(self, legal_actions: list[int], current_phase: int, action: int) -> bool:
        """Allow same phase or bounded forward movement through the phase ring."""

        if int(action) == int(current_phase):
            return True
        if int(current_phase) not in legal_actions or int(action) not in legal_actions:
            return False
        current_idx = legal_actions.index(int(current_phase))
        action_idx = legal_actions.index(int(action))
        forward_distance = (action_idx - current_idx) % len(legal_actions)
        return 0 < forward_distance <= self.max_phase_skip

    def feasible_set(self, legal_actions: Iterable[int], current_phase: int, elapsed_green: int) -> list[int]:
        """Compute ``F_i_t_safe``.

        Args:
            legal_actions: Legal phase IDs.
            current_phase: Current signal phase.
            elapsed_green: Elapsed green time.

        Returns:
            Safe feasible actions.
        """

        legal = [int(a) for a in legal_actions]
        if elapsed_green < self.g_min + self.yellow_time:
            return [int(current_phase)] if int(current_phase) in set(legal) else []
        if self.transition_allowed is not None:
            return [int(a) for a in legal if self.transition_allowed(int(current_phase), int(a))]
        return [int(a) for a in legal if self._default_transition_allowed(legal, int(current_phase), int(a))]

    def project(
        self,
        action: int,
        legal_actions: Iterable[int],
        current_phase: int,
        elapsed_green: int,
        junction_id: str = "",
    ) -> tuple[int, bool, bool]:
        """Apply ``Pi_safe`` and return action, adjustment flag, and config fault flag.

        Args:
            action: Candidate action from RL, LLM, or rollout.
            legal_actions: Legal phase IDs.
            current_phase: Current phase.
            elapsed_green: Elapsed green duration.
            junction_id: Optional ID for logs.

        Returns:
            ``(projected_action, safety_adjusted, config_fault)``.
        """

        legal = [int(a) for a in legal_actions]
        F_i_t_safe = self.feasible_set(legal, current_phase, elapsed_green)
        if int(action) in F_i_t_safe:
            return int(action), False, False
        if elapsed_green < self.g_min + self.yellow_time:
            return int(current_phase), int(action) != int(current_phase), False
        if not F_i_t_safe:
            LOGGER.warning("Empty safe feasible set for %s; extending current phase", junction_id)
            return int(current_phase), int(action) != int(current_phase), True
        projected = min(F_i_t_safe, key=lambda a_bar: abs(int(action) - int(a_bar)))
        return int(projected), int(projected) != int(action), False
