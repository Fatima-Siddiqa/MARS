"""One FX reading for one stock on one date. Shared by the live agent and the walk-forward
evaluation, so what is evaluated is exactly what the user sees (no separate research code path)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.agents.fx import exposure as ex
from app.agents.fx import scoring
from app.agents.fx.profiles import Profile
from app.agents.fx.state import FxState, fx_state
from app.schemas.agent_output import Stance


@dataclass
class Reading:
    as_of: pd.Timestamp
    basket: dict[str, float]
    state: FxState
    exposure: ex.Exposure
    impact_pct: float | None
    score: float
    certainty: dict
    stance: Stance


@dataclass
class Weekly:
    """Weekly log returns prepared once per stock (the evaluation reuses them for every date)."""

    stock: pd.Series
    market: pd.Series
    fx: pd.Series


def prepare_weekly(close: pd.Series, bench: pd.Series, fx: pd.DataFrame, basket: dict) -> Weekly:
    return Weekly(
        ex.weekly_log_returns(close),
        ex.weekly_log_returns(bench),
        ex.basket_returns(fx, basket),
    )


def read(
    profile: Profile,
    weekly: Weekly,
    fx: pd.DataFrame,
    basket: dict[str, float],
    as_of: pd.Timestamp,
) -> Reading | None:
    st = fx_state(fx, basket, as_of)
    if st is None:
        return None
    # the week containing as_of is only complete on its Wednesday close; use weeks ending <= as_of
    e = ex.estimate(weekly.stock, weekly.market, weekly.fx, profile.prior(), end=as_of)
    imp = scoring.impact_pct(e, st)
    sc = scoring.score_of(imp)
    cert = scoring.certainty(e, profile.expected_sign)
    stance = scoring.stance_of(sc, cert["value"], st.regime)
    return Reading(as_of, basket, st, e, imp, sc, cert, stance)
