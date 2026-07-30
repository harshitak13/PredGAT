"""PredGAT-CityGAT predictive risk formula."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class PredictiveRiskWeights:
    """Weights from the Section 6 predictive risk formula."""

    lambda_var: float = 0.8
    lambda_viol: float = 1.5
    beta: float = 0.3
    lambda_ev_pred: float = 3.0
    lambda_ped_pred: float = 1.0
    lambda_transit_pred: float = 0.8
    lambda_event_pred: float = 1.3
    T_ped_max: float = 90.0
    T_transit_max: float = 120.0
    kappa: float = 0.85


class PredictiveRisk:
    """Computes combined PredGAT-CityGAT risk score.

    Args:
        weights: Predictive risk coefficients.
        q_max: Maximum queue length used by spillback tests.
    """

    def __init__(self, weights: PredictiveRiskWeights | None = None, q_max: float = 30.0) -> None:
        self.weights = weights or PredictiveRiskWeights()
        self.q_max = q_max

    def compute(
        self,
        rho_i_t: float,
        Var_WM: float,
        q_hat_trajectory: Iterable[float],
        corridor_clear_rl: bool,
        w_hat_ped_tK: float,
        dev_hat_tK: float,
        P_i_t: Iterable[float],
    ) -> float:
        """Compute ``rho_i_t_pred`` exactly from Section 6.

        Args:
            rho_i_t: Base SafeGAT plus CityGAT risk.
            Var_WM: World model ensemble variance.
            q_hat_trajectory: Predicted queue trajectory for steps 1..K.
            corridor_clear_rl: Whether the EV corridor clears under RL action.
            w_hat_ped_tK: Predicted pedestrian wait at horizon K.
            dev_hat_tK: Predicted transit deviation at horizon K.
            P_i_t: Civic context vector.

        Returns:
            Predictive risk score.
        """

        weights = self.weights
        violations = 0.0
        for k, q_hat in enumerate(q_hat_trajectory, start=1):
            violations += float(q_hat > weights.kappa * self.q_max) * float(np.exp(-weights.beta * k))
        p = np.asarray(list(P_i_t), dtype=np.float32)
        event_term = float(p[3] * p[4]) if p.size >= 5 else 0.0
        return float(
            rho_i_t
            + weights.lambda_var * Var_WM
            + weights.lambda_viol * violations
            + weights.lambda_ev_pred * float(not corridor_clear_rl)
            + weights.lambda_ped_pred * float(w_hat_ped_tK > weights.T_ped_max)
            + weights.lambda_transit_pred * float(dev_hat_tK > weights.T_transit_max)
            + weights.lambda_event_pred * event_term
        )
