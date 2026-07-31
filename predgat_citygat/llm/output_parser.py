"""Robust two-stage LLM output parser."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

ALLOWED_DECISIONS = {"accept", "override"}
ALLOWED_VERDICTS = {"rl_better", "alt_better", "similar"}
ALLOWED_CONFIDENCE = {"high", "moderate", "low"}
ALLOWED_SCENARIOS = {
    "emergency",
    "transit",
    "ped_priority",
    "incident",
    "event_dispersal",
    "peak_hour",
    "normal",
}


def _regex_extract(raw_response: str) -> dict[str, Any]:
    patterns = {
        "decision": r'"decision"\s*:\s*"(accept|override)"',
        "final_phase": r'"final_phase"\s*:\s*(\d+)',
        "trajectory_verdict": r'"trajectory_verdict"\s*:\s*"(rl_better|alt_better|similar)"',
        "dominant_scenario": (
            r'"dominant_scenario"\s*:\s*"(emergency|transit|ped_priority|incident|'
            r'event_dispersal|peak_hour|normal)"'
        ),
        "prediction_confidence": r'"prediction_confidence"\s*:\s*"(high|moderate|low)"',
        "trajectory_reason": r'"trajectory_reason"\s*:\s*"([^"]*)"',
        "scenario_reason": r'"scenario_reason"\s*:\s*"([^"]*)"',
        "temporal_note": r'"temporal_note"\s*:\s*("([^"]*)"|null)',
    }
    data: dict[str, Any] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, raw_response)
        if match:
            if key == "final_phase":
                data[key] = int(match.group(1))
            elif key == "temporal_note":
                data[key] = None if match.group(1) == "null" else match.group(2)
            else:
                data[key] = match.group(1)
    return data


def parse_llm_decision(
    raw_response: str,
    legal_phases: Iterable[int],
    rl_proposed_phase: int,
) -> tuple[dict[str, Any], str | None]:
    """Parse JSON first, then regex fields, and validate.

    Args:
        raw_response: Raw LLM response string.
        legal_phases: Valid signal phases.
        rl_proposed_phase: Fallback phase.

    Returns:
        Parsed decision dictionary and optional fallback reason.
    """

    fallback = {
        "decision": "accept",
        "final_phase": int(rl_proposed_phase),
        "trajectory_verdict": "similar",
        "dominant_scenario": "normal",
        "prediction_confidence": "low",
        "trajectory_reason": "Fallback to RL action.",
        "scenario_reason": "LLM output could not be used.",
        "temporal_note": None,
    }
    try:
        parsed = json.loads(raw_response)
        if not isinstance(parsed, dict):
            return fallback, "parse_error"
    except json.JSONDecodeError:
        parsed = _regex_extract(raw_response)
        if not parsed:
            return fallback, "parse_error"
    legal = {int(p) for p in legal_phases}
    required = {"decision", "final_phase", "trajectory_verdict", "dominant_scenario", "prediction_confidence"}
    if not required.issubset(parsed):
        return fallback, "parse_error"
    try:
        parsed["final_phase"] = int(parsed["final_phase"])
    except (TypeError, ValueError):
        return fallback, "validation_error"
    valid = (
        parsed["decision"] in ALLOWED_DECISIONS
        and parsed["final_phase"] in legal
        and parsed["trajectory_verdict"] in ALLOWED_VERDICTS
        and parsed["prediction_confidence"] in ALLOWED_CONFIDENCE
        and parsed["dominant_scenario"] in ALLOWED_SCENARIOS
    )
    if not valid:
        return fallback, "validation_error"
    parsed.setdefault("trajectory_reason", "")
    parsed.setdefault("scenario_reason", "")
    parsed.setdefault("temporal_note", None)
    return parsed, None
