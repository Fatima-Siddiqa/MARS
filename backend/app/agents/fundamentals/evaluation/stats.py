"""Statistics used by the evaluation (plan section 5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided Wilson score interval for a proportion k / n."""
    if n == 0:
        return 0.0, 1.0
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def binom_greater(k: int, n: int, p0: float) -> float:
    """One-sided exact binomial p-value for H1: rate > p0."""
    if n == 0:
        return float("nan")
    return float(stats.binomtest(k, n, p0, alternative="greater").pvalue)


def newey_west_t(x, lag: int) -> dict:
    """t-test of mean(x) = 0 with a Newey-West (Bartlett kernel) standard error."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(x.mean()) if n else float("nan"), "se": float("nan"),
                "t": float("nan"), "p": float("nan")}
    e = x - x.mean()
    s = e @ e / n
    for lg in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - lg / (lag + 1)) * (e[lg:] @ e[:-lg]) / n
    se = math.sqrt(max(s, 0.0) / n)
    t = x.mean() / se if se > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(t), df=n - 1)) if se > 0 else float("nan")
    return {"n": n, "mean": float(x.mean()), "se": se, "t": float(t), "p": p}


def monthly_ic(df: pd.DataFrame, min_cases: int, x: str = "gap_log", y: str = "excess"
               ) -> pd.DataFrame:
    """Spearman correlation of x and y within each calendar month with >= min_cases cases."""
    month = pd.to_datetime(df["obs_date"]).dt.to_period("M")
    rows = []
    for m, g in df.groupby(month):
        if len(g) < min_cases or g[x].nunique() < 2 or g[y].nunique() < 2:
            continue
        rows.append({"month": str(m), "n": len(g),
                     "ic": float(stats.spearmanr(g[x], g[y]).statistic)})
    return pd.DataFrame(rows, columns=["month", "n", "ic"])


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def residualise(v, size) -> np.ndarray:
    """Residual of v after an OLS fit on size (with intercept)."""
    X = np.column_stack([np.ones(len(size)), np.asarray(size, float)])
    beta, *_ = np.linalg.lstsq(X, np.asarray(v, float), rcond=None)
    return np.asarray(v, float) - X @ beta
