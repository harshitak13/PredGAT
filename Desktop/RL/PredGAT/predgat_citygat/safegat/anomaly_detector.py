"""SafeGAT-style anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass
class AnomalyFlags:
    """Four anomaly categories used by the intervention gate."""

    queue_spike: bool
    sensor_corruption: bool
    spillback: bool
    emergency_event: bool

    @property
    def score(self) -> float:
        """Return the count of active anomaly categories."""

        return float(sum([self.queue_spike, self.sensor_corruption, self.spillback, self.emergency_event]))

    def as_dict(self) -> dict[str, bool]:
        """Return JSON-serializable anomaly flags."""

        return {
            "queue_spike": self.queue_spike,
            "sensor_corruption": self.sensor_corruption,
            "spillback": self.spillback,
            "emergency_event": self.emergency_event,
        }


class AnomalyDetector:
    """EMA z-score detector for queue spikes and safety anomalies.

    Args:
        q_max: Spillback queue threshold.
        alpha_ema: EMA update coefficient.
        tau_q: Queue z-score threshold.
    """

    def __init__(self, q_max: float = 30.0, alpha_ema: float = 0.05, tau_q: float = 3.0) -> None:
        self.q_max = q_max
        self.alpha_ema = alpha_ema
        self.tau_q = tau_q
        self.mean: dict[str, float] = {}
        self.var: dict[str, float] = {}

    def update(self, junction_id: str, observation: np.ndarray, civic_context: Mapping[str, object]) -> AnomalyFlags:
        """Update EMA state and return anomaly flags.

        Args:
            junction_id: Intersection ID.
            observation: Flat observation whose first values contain queues and occupancies.
            civic_context: Civic stream dictionary.

        Returns:
            Anomaly flag dataclass.
        """

        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        q_value = float(np.max(obs[: max(1, min(8, obs.size))]))
        prev_mean = self.mean.get(junction_id, q_value)
        prev_var = self.var.get(junction_id, 1.0)
        delta = q_value - prev_mean
        mean = (1.0 - self.alpha_ema) * prev_mean + self.alpha_ema * q_value
        var = (1.0 - self.alpha_ema) * prev_var + self.alpha_ema * delta * delta
        self.mean[junction_id] = mean
        self.var[junction_id] = max(var, 1e-6)
        z_score = (q_value - mean) / float(np.sqrt(self.var[junction_id]))
        occupancy_slice = obs[-8:] if obs.size >= 8 else obs
        sensor_corruption = bool(np.any(obs < -1e-6) or np.any(occupancy_slice > 1.0 + 1e-6))
        ev = civic_context.get("ev_context", {})
        return AnomalyFlags(
            queue_spike=bool(z_score > self.tau_q),
            sensor_corruption=sensor_corruption,
            spillback=bool(q_value > self.q_max),
            emergency_event=bool(isinstance(ev, Mapping) and ev.get("ev_active", False)),
        )
