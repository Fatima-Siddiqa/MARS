"""Simulated earnings manipulation, used to train and test the detector (no PSX fraud labels exist).

Each scheme changes one real company-year with balanced double entries (assets = liabilities +
equity stays true), then every forensic ratio is recomputed. Tax effects are ignored.
"""
import numpy as np
import pandas as pd

from app.agents.forensics.features import FLOWS, STOCKS, beneish, indices

BASE = STOCKS + FLOWS
SCHEMES = ["fictitious_sales", "channel_stuffing", "capitalise_expense", "inflate_inventory",
           "under_depreciate", "hide_expense"]
SIZE = (0.02, 0.15)          # share of annual sales
DEP_SIZE = (0.30, 0.80)      # share of annual depreciation


def manipulate(cur: pd.DataFrame, scheme: str, rng: np.random.Generator) -> pd.DataFrame:
    c = cur.copy()
    n = len(c)
    x = rng.uniform(*SIZE, n) * c.rev
    if scheme == "fictitious_sales":          # Dr receivables, Cr sales
        c["rev"] += x
        c["ar"] += x
        c["ca"] += x
        profit, assets = x, x
    elif scheme == "channel_stuffing":        # sales pulled forward: goods leave inventory
        cost = (x * (c.cogs / c.rev)).clip(lower=0).fillna(0.7 * x)
        cost = np.minimum(cost, c.inv)
        c["rev"] += x
        c["ar"] += x
        c["cogs"] += cost
        c["inv"] -= cost
        c["ca"] += x - cost
        profit, assets = x - cost, x - cost
    elif scheme == "capitalise_expense":      # operating cost booked as a fixed asset
        take = np.minimum(x, 0.5 * c.sga.fillna(0))
        c["sga"] -= take
        c["cogs"] -= x - take
        c["ppe"] += x
        c["capex"] -= x                       # capex is stored negative
        c["cfo"] += x
        profit, assets = x, x
    elif scheme == "inflate_inventory":       # closing inventory overstated, cost understated
        c["inv"] += x
        c["ca"] += x
        c["cogs"] -= x
        profit, assets = x, x
    elif scheme == "under_depreciate":
        x = rng.uniform(*DEP_SIZE, n) * c.dep.fillna(0)
        c["dep"] -= x
        c["ppe"] += x
        profit, assets = x, x
    elif scheme == "hide_expense":            # expense and its payable left unbooked
        x = np.minimum(x, 0.5 * c.cl)
        c["sga"] = c.sga - np.minimum(x, 0.5 * c.sga.fillna(0))
        c["ap"] = (c.ap - np.minimum(x, 0.8 * c.ap.fillna(0)))
        c["cl"] -= x
        c["tl"] -= x
        profit, assets = x, 0.0
    else:
        raise ValueError(scheme)
    c["ni"] += profit
    c["ebit"] += profit
    c["equity"] += profit
    c["re"] += profit
    c["ta"] += assets
    return c


def split_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur = panel[BASE].copy()
    prev = panel[["p_" + k for k in BASE]].copy()
    prev.columns = BASE
    return cur, prev


def simulate(panel: pd.DataFrame, schemes: list[str], seed: int) -> pd.DataFrame:
    """Original rows (y=0) followed by one manipulated copy per scheme (y=1)."""
    rng = np.random.default_rng(seed)
    cur, prev = split_panel(panel)
    keep = ["key", "country", "sector", "period", "available", "sgi_med", "imputed", "break"]
    frames = [panel.assign(y=0, scheme="none")]
    for s in schemes:
        c = manipulate(cur, s, rng)
        f = pd.concat([panel[keep], c, prev.add_prefix("p_"), indices(c, prev)], axis=1)
        f["sgi_rel"] = f["sgi"] - f["sgi_med"]
        f["m_adj"] = beneish(f, f["sgi"] / f["sgi_med"])
        frames.append(f.assign(y=1, scheme=s))
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["m_score"]).reset_index(drop=True)
