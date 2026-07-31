"""Risk scoring and Top-K LLM intervention selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np


@dataclass
class RiskWeights:
    """SafeGAT plus CityGAT base risk weights."""

    lambda_u: float = 2.0
    lambda_a: float = 1.5
    lambda_q: float = 1.0
    lambda_w: float = 0.5
    lambda_s: float = 1.0
    lambda_civic: float = 1.2
    lambda_ev_hard: float = 1_000_000.0


class InterventionGate:
    """Computes base risk and selects intersections for LLM calls.

    Args:
        weights: Risk weights.
        q_max: Queue normalization constant.
        action_interval: Signal action interval in seconds.
    """

    def __init__(
        self,
        weights: RiskWeights | None = None,
        q_max: float = 30.0,
        action_interval: float = 10.0,
    ) -> None:
        self.weights = weights or RiskWeights()
        self.q_max = q_max
        self.action_interval = action_interval

    def base_risk(
        self,
        u_i_t: float,
        A_i_t: float,
        q_hat_i_t: float,
        w_hat_i_t: float,
        A_spill_i_t: float,
        P_i_t: Iterable[float],
        ev_eta_to_i: float,
    ) -> float:
        """Compute ``rho_i_t`` from the Section 5 formula.

        Args:
            u_i_t: Uncertainty score.
            A_i_t: Anomaly score.
            q_hat_i_t: Predicted queue magnitude.
            w_hat_i_t: Predicted wait magnitude.
            A_spill_i_t: Spillback flag.
            P_i_t: Civic context vector.
            ev_eta_to_i: EV ETA in seconds.

        Returns:
            Base intervention risk.
        """

        p = np.asarray(list(P_i_t), dtype=np.float32)
        hard = float(ev_eta_to_i <= 2.0 * self.action_interval)
        return float(
            self.weights.lambda_u * u_i_t
            + self.weights.lambda_a * A_i_t
            + self.weights.lambda_q * min(q_hat_i_t / max(self.q_max, 1e-6), 1.0)
            + self.weights.lambda_w * min(w_hat_i_t / 120.0, 1.0)
            + self.weights.lambda_s * A_spill_i_t
            + self.weights.lambda_civic * float(np.sum(np.abs(p)))
            + self.weights.lambda_ev_hard * hard
        )

    @staticmethod
    def select_top_k(
        risk_scores: Mapping[str, float],
        k_budget: int,
        hard_trigger_threshold: float = 1_000_000.0,
    ) -> list[str]:
        """Select nonzero Top-K intersections, always including hard EV triggers.

        Args:
            risk_scores: Mapping from intersection ID to risk.
            k_budget: Soft intervention budget.
            hard_trigger_threshold: Score at or above this is always included.

        Returns:
            Ordered intersection IDs for LLM intervention.
        """

        hard = [node for node, score in risk_scores.items() if score >= hard_trigger_threshold]
        candidates = [(node, score) for node, score in risk_scores.items() if score > 0.0 and node not in hard]
        candidates.sort(key=lambda item: item[1], reverse=True)
        selected = hard + [node for node, _ in candidates[: max(0, k_budget)]]
        seen: set[str] = set()
        unique = []
        for node in selected:
            if node not in seen:
                seen.add(node)
                unique.append(node)
        return unique
