"""CityGAT civic context vector construction."""

from __future__ import annotations

from typing import Mapping

import numpy as np


PHASE_WEIGHTS = {"leaving": 1.5, "arriving": 0.8, "peak": 0.3, "none": 0.0}


class CivicContextModule:
    """Builds the seven-dimensional civic vector ``P_i_t``.

    Args:
        event_radius: Radius for crowd features.
        incident_radius: Radius for incident features.
        normalization: Crowd-density normalization constant.
    """

    def __init__(
        self,
        event_radius: float = 1600.0,
        incident_radius: float = 400.0,
        normalization: float = 5000.0,
    ) -> None:
        self.event_radius = event_radius
        self.incident_radius = incident_radius
        self.normalization = normalization

    def build(self, civic_context: Mapping[str, object]) -> np.ndarray:
        """Compute ``P_i_t`` from emergency, event, and incident streams.

        Args:
            civic_context: Combined environment context dictionary.

        Returns:
            Seven-dimensional float32 civic vector.
        """

        ev_context = civic_context.get("ev_context", {})
        event_context = civic_context.get("event_context", {})
        incident_context = civic_context.get("incident_context", {})
        if not isinstance(ev_context, Mapping):
            ev_context = {}
        events = list(event_context.get("active_events", [])) if isinstance(event_context, Mapping) else []
        incidents = (
            list(incident_context.get("nearby_incidents", [])) if isinstance(incident_context, Mapping) else []
        )
        eta = float(ev_context.get("ev_eta_to_i", float("inf")))
        planned_route = set(ev_context.get("ev_planned_route", []))
        junction_id = str(civic_context.get("junction_id", ""))
        density = 0.0
        leaving_flag = 0.0
        for event in events:
            dist = float(event.get("distance_to_i", float("inf")))
            phase = str(event.get("phase", "none"))
            if dist <= self.event_radius:
                phase_weight = PHASE_WEIGHTS.get(phase, 0.3)
                attendance = float(event.get("expected_attendance", 0.0))
                density += attendance * phase_weight / ((dist + 1e-3) ** 2)
                leaving_flag = max(leaving_flag, float(phase == "leaving"))
        density = float(np.clip(density / max(self.normalization, 1e-6), 0.0, 1.0))
        incident_scores = []
        capacities = []
        for incident in incidents:
            if float(incident.get("distance_to_i", float("inf"))) <= self.incident_radius:
                confidence = float(incident.get("confidence_score", 0.0))
                age = float(incident.get("age_steps", 0.0))
                incident_scores.append(confidence * max(1.0 - age / 60.0, 0.0))
                capacities.append(float(incident.get("capacity_factor", 0.0)))
        incident_risk = float(np.clip(sum(incident_scores), 0.0, 1.0))
        capacity_factor = float(np.mean(capacities)) if capacities else 0.0
        return np.asarray(
            [
                float(bool(ev_context.get("ev_active", False))),
                1.0 - min(eta / 120.0, 1.0) if np.isfinite(eta) else 0.0,
                float(junction_id in planned_route),
                density,
                leaving_flag,
                incident_risk,
                capacity_factor,
            ],
            dtype=np.float32,
        )
