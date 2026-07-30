"""Metrics for PredGAT-CityGAT evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

# Fix 3: Fixed baselines representing a random / fixed-phase policy on the 4x4
# SUMO grid. These are the denominators used to convert raw traffic metrics into
# 0-100 scores. Override via the `normalizers` argument if you have real baseline
# numbers from your environment.
DEFAULT_BASELINES: dict[str, float] = {
    "QL": 15.0,        # mean queue length under a fixed-cycle baseline (vehicles)
    "Delay": 40.0,     # mean delay under fixed-cycle baseline (seconds)
    "Throughput": 5.0, # throughput per step under fixed-cycle baseline (vehicles)
}

def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


@dataclass
class MetricsAccumulator:
    """Accumulates traffic, SafeGAT, PredGAT, CityGAT, and LLM metrics."""

    trip_times: list[float] = field(default_factory=list)
    queue_lengths: list[float] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)
    throughput: list[float] = field(default_factory=list)
    intervention_flags: list[float] = field(default_factory=list)
    override_flags: list[float] = field(default_factory=list)
    safety_adjusted: list[float] = field(default_factory=list)
    safety_violations: list[float] = field(default_factory=list)
    llm_latencies: list[float] = field(default_factory=list)
    wm_losses: list[float] = field(default_factory=list)
    wm_variances: list[float] = field(default_factory=list)
    imagined_fractions: list[float] = field(default_factory=list)
    spillback_predictions: list[float] = field(default_factory=list)
    corridor_clearance: list[float] = field(default_factory=list)
    ev_delay_reduction: list[float] = field(default_factory=list)
    event_clearance_time: list[float] = field(default_factory=list)
    civic_trigger: list[float] = field(default_factory=list)
    clearance_bonus: list[float] = field(default_factory=list)
    trigger_reasons: dict[str, int] = field(default_factory=dict)

    def update_from_step(self, row: Mapping[str, object]) -> None:
        """Update metrics from one step log row.

        Args:
            row: Step metric dictionary.
        """

        self.queue_lengths.append(float(row.get("queue_length", 0.0)))
        self.delays.append(float(row.get("delay", 0.0)))
        self.throughput.append(float(row.get("throughput", 0.0)))
        self.intervention_flags.append(float(row.get("llm_invoked", False)))
        self.override_flags.append(float(row.get("llm_decision", "") == "override"))
        self.safety_adjusted.append(float(row.get("safety_adjusted", False)))
        self.safety_violations.append(float(row.get("safety_violation", False)))
        latency = row.get("latency_ms")
        if latency is not None:
            self.llm_latencies.append(float(latency))
        self.wm_losses.append(float(row.get("wm_loss", 0.0)))
        self.wm_variances.append(float(row.get("wm_variance", 0.0)))
        self.imagined_fractions.append(float(row.get("imagined_transition_fraction", 0.0)))
        self.spillback_predictions.append(float(row.get("spillback_prediction_correct", 0.0)))
        self.corridor_clearance.append(float(row.get("corridor_clear", 0.0)))
        self.ev_delay_reduction.append(float(row.get("ev_corridor_delay_reduction", 0.0)))
        self.event_clearance_time.append(float(row.get("event_queue_clearance_time", 0.0)))
        self.civic_trigger.append(float(row.get("civic_trigger", False)))
        self.clearance_bonus.append(float(row.get("clearance_bonus", 0.0) > 0.0))
        reason = str(row.get("trigger_reason", "normal"))
        self.trigger_reasons[reason] = self.trigger_reasons.get(reason, 0) + 1

    def summary(self) -> dict[str, object]:
        """Return all requested scalar metrics.

        Returns:
            JSON-serializable metrics dictionary.
        """

        lat = np.asarray(self.llm_latencies, dtype=np.float32)
        return {
            "ATT": _mean(self.trip_times),
            "QL": _mean(self.queue_lengths),
            "Delay": _mean(self.delays),
            "Throughput": _mean(self.throughput),
            "intervention_ratio": _mean(self.intervention_flags),
            "override_rate": _mean(self.override_flags),
            "safety_adjustment_rate": _mean(self.safety_adjusted),
            "safety_violation_rate": _mean(self.safety_violations),
            "llm_call_count": int(len(self.llm_latencies)),
            "llm_latency_mean_ms": float(lat.mean()) if lat.size else 0.0,
            "llm_latency_p95_ms": float(np.percentile(lat, 95)) if lat.size else 0.0,
            "llm_latency_p99_ms": float(np.percentile(lat, 99)) if lat.size else 0.0,
            "wm_loss_mean": _mean(self.wm_losses),
            "wm_variance_mean": _mean(self.wm_variances),
            "imagined_transition_fraction": _mean(self.imagined_fractions),
            "spillback_prediction_accuracy": _mean(self.spillback_predictions),
            "corridor_clearance_rate": _mean(self.corridor_clearance),
            "ev_corridor_delay_reduction": _mean(self.ev_delay_reduction),
            "event_queue_clearance_time": _mean(self.event_clearance_time),
            "civic_trigger_rate": _mean(self.civic_trigger),
            "clearance_bonus_awarded_rate": _mean(self.clearance_bonus),
            "trigger_reason_breakdown": self.trigger_reasons,
        }


def composite_score(metrics: Mapping[str, float], normalizers: Mapping[str, float] | None = None) -> float:
    """Compute the requested 0-100 LLM backend composite score.

    The score is composed of three sub-scores:
    - **Traffic efficiency** (35 %): measures how much queue length and delay
      the policy achieves *relative to a fixed-cycle baseline*. Capped at 100.
    - **Intervention control** (40 %): fraction of steps where the LLM did not
      override the RL action. High score = trustworthy RL policy.
    - **Large-network throughput** (25 %): vehicles served per step relative to
      the fixed-cycle baseline.

    Fix 3: baselines are now taken from ``normalizers`` (or ``DEFAULT_BASELINES``
    if not provided) instead of being derived from the metric itself, which
    previously caused the traffic term to always equal zero.

    Args:
        metrics: Metric summary from :class:`MetricsAccumulator`.
        normalizers: Optional override for baseline normalizing maxima.
            Keys: ``"QL"``, ``"Delay"``, ``"Throughput"``.

    Returns:
        Composite score in ``[0, 100]``.
    """

    baselines = dict(DEFAULT_BASELINES)
    if normalizers:
        baselines.update(normalizers)

    ql_norm = max(float(baselines.get("QL", 15.0)), 1e-6)
    delay_norm = max(float(baselines.get("Delay", 40.0)), 1e-6)
    throughput_norm = max(float(baselines.get("Throughput", 5.0)), 1e-6)

    # How much better than the baseline are we?  Values below baseline → > 0.
    # A policy matching baseline gets 0.5 on each axis; better policy gets > 0.5.
    ql_ratio = float(metrics.get("QL", 0.0)) / ql_norm
    delay_ratio = float(metrics.get("Delay", 0.0)) / delay_norm
    traffic_efficiency_score = float(np.clip(100.0 * (1.0 - 0.5 * ql_ratio - 0.5 * delay_ratio), 0.0, 100.0))

    intervention_control_score = 100.0 * (1.0 - float(metrics.get("override_rate", 0.0)))

    throughput_ratio = float(metrics.get("Throughput", 0.0)) / throughput_norm
    large_network_reward_score = float(np.clip(100.0 * throughput_ratio, 0.0, 100.0))

    composite = 0.35 * traffic_efficiency_score + 0.40 * intervention_control_score + 0.25 * large_network_reward_score
    return float(np.clip(composite, 0.0, 100.0))
