"""CityGAT reward shaping."""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from .civic_context_module import PHASE_WEIGHTS


class ShapedReward:
    """Computes bounded base reward plus CityGAT shaping terms.

    Args:
        q_max: Queue normalization maximum.
        phi_clear: Clearance bonus multiplier.
        phi_event: Event penalty multiplier.
        phi_ped: Pedestrian penalty multiplier.
        eta_clear: Clearance bonus scale.
        q_clear_thresh_fraction: Queue threshold as fraction of q_max.
        T_ped_max: Pedestrian wait threshold.
    """

    def __init__(
        self,
        q_max: float = 30.0,
        phi_clear: float = 0.25,
        phi_event: float = 0.2,
        phi_ped: float = 0.15,
        eta_clear: float = 0.3,
        q_clear_thresh_fraction: float = 0.2,
        T_ped_max: float = 90.0,
    ) -> None:
        self.q_max = q_max
        self.phi_clear = phi_clear
        self.phi_event = phi_event
        self.phi_ped = phi_ped
        self.eta_clear = eta_clear
        self.q_clear_thresh = q_clear_thresh_fraction * q_max
        self.T_ped_max = T_ped_max

    def compute(
        self,
        queue_lengths: Iterable[float],
        prev_queue_mean: float,
        civic_context: Mapping[str, object],
        phase_allows_EV_approach: bool = False,
        q_ev_lane: float = 0.0,
        w_ped_i_t: float = 0.0,
    ) -> tuple[float, dict[str, float]]:
        """Compute shaped reward and component diagnostics.

        Args:
            queue_lengths: Queue lengths for local lanes.
            prev_queue_mean: Previous mean queue for event spillover.
            civic_context: Combined civic context.
            phase_allows_EV_approach: Whether the phase serves EV approach lane.
            q_ev_lane: EV approach-lane queue.
            w_ped_i_t: Pedestrian wait seconds.

        Returns:
            ``(reward, components)``.
        """

        queues = np.asarray(list(queue_lengths), dtype=np.float32)
        if queues.size == 0:
            queues = np.zeros(1, dtype=np.float32)
        q_i_t = float(np.mean(queues))
        r_i_t_base = -min(q_i_t / max(self.q_max, 1e-6), 1.0)
        ev_context = civic_context.get("ev_context", {})
        is_on_route = bool(
            isinstance(ev_context, Mapping)
            and civic_context.get("junction_id", "") in set(ev_context.get("ev_planned_route", []))
            and ev_context.get("ev_active", False)
        )
        clearance_bonus = self.eta_clear * float(
            is_on_route and phase_allows_EV_approach and q_ev_lane < self.q_clear_thresh
        )
        event_context = civic_context.get("event_context", {})
        events = list(event_context.get("active_events", [])) if isinstance(event_context, Mapping) else []
        event_spillover_penalty = 0.0
        for event in events:
            phase_weight = PHASE_WEIGHTS.get(str(event.get("phase", "none")), 0.3)
            crowd_density = float(event.get("expected_attendance", 0.0)) / 5000.0
            event_spillover_penalty += crowd_density * phase_weight * max(q_i_t - prev_queue_mean, 0.0) / self.q_max
        ped_overflow_penalty = max(w_ped_i_t - self.T_ped_max, 0.0) / self.T_ped_max
        reward = (
            r_i_t_base
            + self.phi_clear * clearance_bonus
            - self.phi_event * event_spillover_penalty
            - self.phi_ped * ped_overflow_penalty
        )
        components = {
            "base_reward": float(r_i_t_base),
            "clearance_bonus": float(clearance_bonus),
            "event_penalty": float(event_spillover_penalty),
            "ped_penalty": float(ped_overflow_penalty),
        }
        return float(reward), components
