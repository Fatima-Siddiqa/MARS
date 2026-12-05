"""Market-regime labels shared by the technical agent, its model card and evaluation scripts.

Current definition (technical proxy, uses only data up to each day):
    KSE-100 close above its own 200-day SMA -> "KSE uptrend (>200d SMA)"
    below                                   -> "KSE downtrend (<200d SMA)"
    fewer than 200 days of history          -> "unknown"

The names match the `by_regime` keys already written to technical_model_card.json. When the team's
macro regimes (PKR depreciation, inflation, SBP policy) are ready, replace `regime_series` and
regenerate the model card so reliability is measured on the same regimes the synthesis agent uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN, UNKNOWN = "KSE uptrend (>200d SMA)", "KSE downtrend (<200d SMA)", "unknown"


def regime_series(bench: pd.Series | None) -> pd.Series:
    if bench is None or bench.empty:
        return pd.Series(dtype=object)
    sma = bench.rolling(200).mean()
    lab = pd.Series(np.where(bench > sma, UP, DOWN), index=bench.index)
    return lab.where(sma.notna(), UNKNOWN)


def regime_at(bench: pd.Series | None, date: pd.Timestamp) -> str:
    if bench is None or bench.empty:
        return UNKNOWN
    s = regime_series(bench)
    s = s[s.index <= date]
    return str(s.iloc[-1]) if len(s) else UNKNOWN
