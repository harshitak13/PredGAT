"""State augmentation helpers for temporal, civic, and traffic observations."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def temporal_embedding(sim_seconds: float, day_of_week: int = 0) -> np.ndarray:
    """Build the requested six-dimensional temporal embedding.

    Args:
        sim_seconds: Current simulation time in seconds.
        day_of_week: Day index in ``[0, 6]``.

    Returns:
        A vector containing hour cycle, weekday cycle, and peak/off-peak/night one-hot values.
    """

    hour = (sim_seconds / 3600.0) % 24.0
    dow = float(day_of_week % 7)
    is_peak = 7.0 <= hour < 10.0 or 16.0 <= hour < 19.0
    is_night = hour < 6.0 or hour >= 22.0
    peak_onehot = [1.0 if is_peak else 0.0, 1.0 if not is_peak and not is_night else 0.0,
                   1.0 if is_night else 0.0]
    values = [
        math.sin(2.0 * math.pi * hour / 24.0),
        math.cos(2.0 * math.pi * hour / 24.0),
        math.sin(2.0 * math.pi * dow / 7.0),
        math.cos(2.0 * math.pi * dow / 7.0),
        *peak_onehot,
    ]
    return np.asarray(values, dtype=np.float32)


def emergency_vector(ev_context: Mapping[str, object], action_interval: float = 10.0) -> np.ndarray:
    """Encode the emergency vehicle stream.

    Args:
        ev_context: Emergency stream dictionary.
        action_interval: Action interval in seconds, used as a normalization fallback.

    Returns:
        Seven emergency features: active, type one-hot, ETA, urgency, and blocked flag.
    """

    ev_type = str(ev_context.get("ev_type", "none"))
    type_onehot = [float(ev_type == label) for label in ("ambulance", "fire", "police", "none")]
    eta = float(ev_context.get("ev_eta_to_i", float("inf")))
    eta_norm = 1.0 if math.isinf(eta) else min(eta / max(120.0, action_interval), 1.0)
    values = [
        float(bool(ev_context.get("ev_active", False))),
        *type_onehot,
        eta_norm,
        float(ev_context.get("ev_urgency", 0.0)),
        float(bool(ev_context.get("corridor_blocked", False))),
    ]
    return np.asarray(values, dtype=np.float32)


def vulnerable_vector(context: Mapping[str, object]) -> np.ndarray:
    """Encode pedestrian and transit state into five features.

    Args:
        context: Civic context dictionary from an environment wrapper.

    Returns:
        Pedestrian wait, crossing flag, transit flag, schedule deviation, passenger load.
    """

    return np.asarray(
        [
            float(context.get("ped_wait_normalized", 0.0)),
            float(context.get("crossing_active", False)),
            float(context.get("transit_active", False)),
            float(context.get("schedule_deviation_normalized", 0.0)),
            float(context.get("passenger_load_normalized", 0.0)),
        ],
        dtype=np.float32,
    )


def incident_vector(incident_context: Mapping[str, object], incident_radius: float = 400.0) -> np.ndarray:
    """Encode nearby incident status into three features.

    Args:
        incident_context: Incident stream dictionary.
        incident_radius: Radius for active incident aggregation.

    Returns:
        Active flag, mean capacity factor, and normalized age.
    """

    incidents = list(incident_context.get("nearby_incidents", []))
    active = [i for i in incidents if float(i.get("distance_to_i", float("inf"))) <= incident_radius]
    if not active:
        return np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    capacity = float(np.mean([float(i.get("capacity_factor", 0.0)) for i in active]))
    age = float(np.mean([min(float(i.get("age_steps", 0.0)) / 60.0, 1.0) for i in active]))
    return np.asarray([1.0, capacity, age], dtype=np.float32)


def build_augmented_state(
    x_i_t: Sequence[float],
    tau_t: Sequence[float],
    EV_i_t: Sequence[float],
    V_i_t: Sequence[float],
    I_i_t: Sequence[float],
    P_i_t: Sequence[float],
) -> np.ndarray:
    """Concatenate ``x_i_t_aug = [x_i_t, tau_t, EV_i_t, V_i_t, I_i_t, P_i_t]``.

    Args:
        x_i_t: Base observation.
        tau_t: Temporal embedding.
        EV_i_t: Emergency vehicle features.
        V_i_t: Vulnerable-road-user and transit features.
        I_i_t: Incident features.
        P_i_t: Seven-dimensional civic context vector.

    Returns:
        A float32 augmented state vector.
    """

    arrays = [np.asarray(v, dtype=np.float32).reshape(-1) for v in (x_i_t, tau_t, EV_i_t, V_i_t, I_i_t, P_i_t)]
    return np.concatenate(arrays).astype(np.float32)
