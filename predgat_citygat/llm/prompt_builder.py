"""Prompt construction for selective LLM intervention."""

from __future__ import annotations

from typing import Any, Mapping


def build_intervention_prompt(context: Mapping[str, Any]) -> str:
    """Build the 13-section PredGAT-CityGAT intervention prompt.

    Args:
        context: Prompt fields including trajectory, civic, risk, and legal action data.

    Returns:
        Prompt string requesting valid JSON only.
    """

    legal_phases = context.get("legal_phases", [])
    K = context.get("K", 5)
    return f"""=== (i) ROLE ===
You are a traffic-signal intervention model for PredGAT-CityGAT. Decide whether to accept the
RL phase or override it with a legal alternative.

=== (ii) INTERSECTION ===
Intersection ID      : {context.get("intersection_id")}
Legal phases         : {legal_phases}
Current phase        : {context.get("current_phase")}
RL proposed phase    : {context.get("rl_proposed_phase")}
Best alternative     : {context.get("alternative_phase")}

=== (iii) CURRENT TRAFFIC SNAPSHOT ===
Queue lengths        : {context.get("queue_lengths")}
Waiting times        : {context.get("waiting_times")}
Occupancy            : {context.get("occupancy")}
Neighbor occupancy   : {context.get("neighbor_occupancy")}

=== (iv) RL Q-VALUES AND CONFIDENCE ===
Q-values             : {context.get("q_values")}
Confidence margin    : {context.get("confidence_margin")}

=== (v) SAFEGAT ANOMALIES ===
Anomaly flags        : {context.get("anomaly_flags")}
Base risk            : {context.get("risk_score_base")}

=== (vi) PREDGAT ROLLOUT: RL ACTION ===
Predicted queues     : {context.get("predicted_queue_rl")}
Spillback flags      : {context.get("spillback_rl")}
Corridor clear       : {context.get("predicted_corridor_clear_rl")}
Ped wait t+{K}       : {context.get("predicted_ped_wait_rl")}
Transit dev t+{K}    : {context.get("predicted_deviation_rl")}

=== (vii) PREDGAT ROLLOUT: ALTERNATIVE ACTION ===
Predicted queues     : {context.get("predicted_queue_alt")}
Spillback flags      : {context.get("spillback_alt")}
Corridor clear       : {context.get("predicted_corridor_clear_alt")}
Ped wait t+{K}       : {context.get("predicted_ped_wait_alt")}
Transit dev t+{K}    : {context.get("predicted_deviation_alt")}

=== (viii) WORLD MODEL UNCERTAINTY ===
WM variance          : {context.get("wm_variance")}
Prediction confidence: {context.get("wm_confidence")}

=== (ix) EMERGENCY CONTEXT ===
EV active            : {context.get("ev_active")}
EV type              : {context.get("ev_type")}
EV ETA               : {context.get("ev_eta_to_i")}
EV route contains i  : {context.get("ev_on_route")}
EV urgency           : {context.get("ev_urgency")}

=== (x) CIVIC CONTEXT ===
Civic vector P_i_t   : {context.get("P_i_t")}
Events               : {context.get("active_events")}
Incidents            : {context.get("nearby_incidents")}

=== (xi) TEMPORAL CONTEXT ===
Temporal embedding   : {context.get("tau_t")}
Time description     : {context.get("time_description")}

=== (xii) TRIGGER SUMMARY ===
Risk score (pred)    : {context.get("risk_score_pred")}
Trigger reason       : {context.get("trigger_reason")}

=== (xiii) REASONING INSTRUCTIONS ===
Step 1 - TRAJECTORY ASSESSMENT:
  Compare RL rollout vs alternative. Consider queue evolution, spillback timing and severity,
  prediction confidence. If WM variance is high, weight current state more heavily.

Step 2 - SCENARIO FUTURES (reason only about active scenarios):
  Emergency: predicted corridor clear before EV arrives? RL={context.get("predicted_corridor_clear_rl")}, alt={context.get("predicted_corridor_clear_alt")}
  Events: does crowd dispersal worsen queue trajectory?
  Pedestrian: predicted wait at t+{K}? RL={context.get("predicted_ped_wait_rl")}s, alt={context.get("predicted_ped_wait_alt")}s
  Transit: deviation trajectory? RL={context.get("predicted_deviation_rl")}s, alt={context.get("predicted_deviation_alt")}s
  Incident: predicted queue overflow? RL={context.get("predicted_overflow_rl")}

Step 3 - TEMPORAL REASONING:
  Is queue spike consistent with active time pattern?
  Sustained (peak hours) or transient (off-peak)?
  Does temporal trend affect rollout credibility?

Step 4 - DECISION:
  Base decision primarily on PREDICTED TRAJECTORY, not current snapshot.
  If WM variance is high, defer to RL unless a civic signal (EV, event, incident) strongly overrides.
  If override: select the legal phase from {legal_phases} with the better predicted trajectory.

Respond ONLY with valid JSON (no markdown, no preamble):
{{
  "decision": "accept" | "override",
  "final_phase": <int from legal_phases>,
  "trajectory_verdict": "rl_better" | "alt_better" | "similar",
  "dominant_scenario": "emergency" | "transit" | "ped_priority" | "incident" | "event_dispersal" | "peak_hour" | "normal",
  "prediction_confidence": "high" | "moderate" | "low",
  "trajectory_reason": "<one sentence>",
  "scenario_reason": "<one sentence>",
  "temporal_note": "<one sentence or null>"
}}"""
