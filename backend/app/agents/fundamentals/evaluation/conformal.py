"""Conformal prediction intervals (plan section 7): split conformal and adaptive conformal
inference (ACI; Gibbs & Candès, 2021, "Adaptive conformal inference under distribution shift",
NeurIPS 34).

Both use absolute-residual scores s = |y - y_hat| from predictions made out of sample, so the
interval is y_hat ± q. Split conformal: q = the ceil((n+1)(1-alpha))-th smallest calibration
score (finite-sample coverage >= 1-alpha under exchangeability). ACI: the working miscoverage
level alpha_t is nudged after each observed error, alpha_{t+1} = alpha_t + gamma (alpha - err_t),
which keeps long-run coverage near 1-alpha even when the error distribution drifts.
"""

from __future__ import annotations

import math

import numpy as np

# Fixed before any Phase 2 result was computed:
GAMMA = 0.005  # ACI step size used in Gibbs & Candès (2021)
MIN_CALIBRATION = 50  # calibration scores needed before an interval is issued
KNN_EXCESS = 30  # past cases whose median excess return is the point prediction for (b);
#                 30 because only 40-140 matured cases exist in the first development months


def conformal_quantile(scores, alpha: float) -> float:
    """Split-conformal radius; inf when there are too few scores for this level."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0 or alpha <= 0:
        return math.inf
    if alpha >= 1:
        return 0.0
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(s[k - 1])


class ACI:
    """Adaptive conformal inference for one nominal level (feedback may arrive late)."""

    def __init__(self, alpha: float, gamma: float = GAMMA):
        self.alpha, self.gamma, self.alpha_t = alpha, gamma, alpha
        self.path: list[float] = []

    def radius(self, scores) -> float:
        return conformal_quantile(scores, self.alpha_t)

    def update(self, errors) -> None:
        """errors: 1 where the realised value fell outside its ACI interval, else 0."""
        for e in errors:
            self.alpha_t += self.gamma * (self.alpha - float(e))
        self.path.append(self.alpha_t)


def knn_median(gaps, values, gap: float, k: int = KNN_EXCESS) -> float | None:
    """Median of `values` over the k past cases with the closest gap (None if too few)."""
    gaps, values = np.asarray(gaps, float), np.asarray(values, float)
    if len(gaps) < k:
        return None
    idx = np.argsort(np.abs(gaps - gap))[:k]
    return float(np.median(values[idx]))
