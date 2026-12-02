"""Forensic ratios. Everything is computed from a current-year row and the row one year earlier,
so the manipulation simulator (simulate.py) can change a row and recompute the same numbers.
"""
import numpy as np
import pandas as pd

from app.ingestion.statements import Company, available_companies, load_cached

FLOWS = ["rev", "cogs", "sga", "ebit", "ni", "int", "cfo", "dep", "capex",
         "nii", "prov", "pbt", "invgain"]
STOCKS = ["ar", "inv", "ca", "cash", "ppe", "lti", "ta", "ap", "cl", "tl", "ltd", "re", "equity",
          "loans", "allow", "deposits", "stb"]
M_COEF = {"dsri": 0.920, "gmi": 0.528, "aqi": 0.404, "sgi": 0.892, "depi": 0.115,
          "sgai": -0.172, "tata": 4.679, "lvgi": -0.327}
M_CONST = -4.84
BREAK = 0.20          # quarter-on-quarter jump in total assets treated as a structural change

# Inputs of the trained corporate models (all are differences/indices, not company size)
ML_CORP = ["dsri", "gmi", "aqi", "sgi_rel", "depi", "sgai", "lvgi", "tata", "wc_acc", "ar_gap",
           "inv_gap", "ap_gap", "d_soft", "d_roa", "d_cfo", "d_capex"]
# Inputs of the model trained on real fraud labels: scale-free ratios that exist both in the US
# fraud data (Bao et al. 2020) and in PSX statements (no SG&A or capex in the US file)
ML_REAL = ["dsri", "gmi", "aqi", "sgi_rel", "depi", "lvgi", "tata", "wc_acc", "ar_gap", "inv_gap",
           "ap_gap", "d_soft", "d_roa", "d_cfo", "soft_assets", "reoa", "ebit_ta", "roa", "dch_rec",
           "dch_inv", "ch_cs"]
ML_BANK = ["loan_growth", "prov_rate", "d_allow", "nim_chg", "d_roa", "equity_assets",
           "stb_assets", "invgain_share", "loan_dep", "asset_growth"]


def trailing_year(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Trailing-12-month sum; one missing quarter is filled with the mean of the other three."""
    n = s.rolling(4, min_periods=1).count()
    ttm = s.rolling(4, min_periods=3).mean() * 4
    ok = n.ge(3) & (np.arange(len(s)) >= 3)
    return ttm.where(ok), (n == 3) & ok


def base_frame(q: pd.DataFrame) -> pd.DataFrame:
    """Balance-sheet levels + trailing-12-month flows, one row per quarter."""
    b = q[STOCKS].copy()
    imputed = pd.Series(False, index=q.index)
    annual = {f for f in ("cfo", "capex") if bool(q["cf_annual"].iloc[0])}
    annual |= {"dep"} if bool(q["dep_annual"].iloc[0]) else set()
    for f in FLOWS:
        if f in annual:
            b[f] = q[f]
            continue
        b[f], imp = trailing_year(q[f])
        if f in ("rev", "ni", "cfo"):
            imputed |= imp
    b["imputed"] = imputed
    # Items a company simply does not have are reported as blank, not zero.
    has_bs = b["ta"].notna()
    for f in ("ltd", "lti", "inv"):
        b[f] = b[f].fillna(0.0).where(has_bs)
    jump = np.log(q["ta"]).diff().abs() > BREAK
    b["break"] = jump.rolling(4, min_periods=1).max().fillna(0).astype(bool)
    return b


def _div(a, b):
    return a / b.where(b.abs() > 1e-9)


def _index(a, b, lo=0.2, hi=5.0):
    """Ratio of ratios, clipped so a tiny denominator cannot dominate the score."""
    return _div(a, b).clip(lo, hi)


def indices(c: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Corporate forensic ratios for current rows `c` against year-earlier rows `p`."""
    o = pd.DataFrame(index=c.index)
    o["dsri"] = _index(_div(c.ar, c.rev), _div(p.ar, p.rev))
    gm, gmp = _div(c.rev - c.cogs, c.rev), _div(p.rev - p.cogs, p.rev)
    o["gmi"] = _index(gmp, gm).where((gm > 0) & (gmp > 0))
    soft = 1 - _div(c.ca + c.ppe + c.lti, c.ta)
    softp = 1 - _div(p.ca + p.ppe + p.lti, p.ta)
    # below 1% of assets the ratio is rounding noise
    o["aqi"] = _index(soft, softp).where((soft > 0.01) & (softp > 0.01), 1.0)
    o.loc[soft.isna() | softp.isna(), "aqi"] = np.nan
    o["sgi"] = _index(c.rev, p.rev)
    o["depi"] = _index(_div(p.dep, p.dep + p.ppe), _div(c.dep, c.dep + c.ppe))
    o["sgai"] = _index(_div(c.sga, c.rev), _div(p.sga, p.rev))
    o["lvgi"] = _index(_div(c.ltd + c.cl, c.ta), _div(p.ltd + p.cl, p.ta))
    # capped like the ratio indices; Beneish (1999) also limited extreme values
    o["tata"] = _div(c.ni - c.cfo, c.ta).clip(-1, 1)

    avg_ta = (c.ta + p.ta) / 2
    wc, wcp = c.ca - c.cash - c.cl, p.ca - p.cash - p.cl
    o["wc_acc"] = _div(wc - wcp, avg_ta)
    rev_g = _div(c.rev, p.rev)
    o["ar_gap"] = (_div(c.ar, p.ar) - rev_g).clip(-3, 3)
    o["inv_gap"] = (_div(c.inv, p.inv) - rev_g).clip(-3, 3)
    o["ap_gap"] = (_div(c.ap, p.ap) - rev_g).clip(-3, 3)
    o["d_soft"] = _div(c.ta - c.ppe - c.cash, c.ta) - _div(p.ta - p.ppe - p.cash, p.ta)
    o["d_roa"] = _div(c.ni, c.ta) - _div(p.ni, p.ta)
    o["d_cfo"] = _div(c.cfo, c.ta) - _div(p.cfo, p.ta)
    o["d_capex"] = _div(p.capex, p.ta) - _div(c.capex, c.ta)  # capex is stored negative

    # levels and changes used by Dechow et al. (2011) and Bao et al. (2020)
    o["soft_assets"] = _div(c.ta - c.ppe - c.cash, c.ta)
    o["reoa"] = _div(c.re, c.ta).clip(-5, 5)
    o["ebit_ta"] = _div(c.ebit, c.ta).clip(-1, 1)
    o["roa"] = _div(c.ni, c.ta).clip(-1, 1)
    o["dch_rec"] = _div(c.ar - p.ar, avg_ta).clip(-1, 1)
    o["dch_inv"] = _div(c.inv - p.inv, avg_ta).clip(-1, 1)
    o["ch_cs"] = (_div(c.rev - (c.ar - p.ar), p.rev) - 1).clip(-3, 3)   # growth in cash sales

    o["cash_conv"] = _div(c.cfo, c.ni).where(c.ni > 0)
    o["cfo_neg_ni_pos"] = (c.cfo < 0) & (c.ni > 0)
    core = list(M_COEF)
    o["m_missing"] = o[core].isna().sum(axis=1)
    o["m_score"] = beneish(o)
    o["z2"] = (3.25 + 6.56 * _div(c.ca - c.cl, c.ta) + 3.26 * _div(c.re, c.ta)
               + 6.72 * _div(c.ebit, c.ta) + 1.05 * _div(c.equity, c.tl))
    return o


def beneish(o: pd.DataFrame, sgi: pd.Series | None = None) -> pd.Series:
    """8-variable Beneish M. A missing index is set to 1 (no change); M needs the four key ones."""
    x = o if sgi is None else o.assign(sgi=sgi)
    m = pd.Series(M_CONST, index=x.index, dtype=float)
    for k, w in M_COEF.items():
        m = m + w * x[k].fillna(0.0 if k == "tata" else 1.0)
    return m.where(x[["dsri", "sgi", "tata", "lvgi"]].notna().all(axis=1))


def bank_indices(c: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame(index=c.index)
    avg_loans = (c.loans + p.loans) / 2
    o["loan_growth"] = _div(c.loans, p.loans) - 1
    o["prov_rate"] = _div(c.prov, avg_loans)
    o["allow_ratio"] = _div(c.allow.abs(), c.loans)
    o["d_allow"] = _div(o["allow_ratio"], _div(p.allow.abs(), p.loans)) - 1
    o["release_share"] = _div(-c.prov, c.pbt).clip(lower=0).where(c.pbt > 0)
    o["invgain_share"] = _div(c.invgain, c.pbt).where(c.pbt > 0).clip(-1, 1)
    o["equity_assets"] = _div(c.equity, c.ta)
    o["stb_assets"] = _div(c.stb, c.ta)
    o["loan_dep"] = _div(c.loans, c.deposits)
    o["asset_growth"] = _div(c.ta, p.ta) - 1
    o["nim_chg"] = _div(c.nii, c.ta) - _div(p.nii, p.ta)
    o["d_roa"] = _div(c.ni, c.ta) - _div(p.ni, p.ta)
    return o


def company_features(c: Company, q: pd.DataFrame | None = None) -> pd.DataFrame:
    """Base row + year-earlier row (prefix p_) + ratios for one company, all quarters."""
    q = load_cached(c.key) if q is None else q
    b = base_frame(q)
    cur, prev = b[STOCKS + FLOWS], b[STOCKS + FLOWS].shift(4)
    f = bank_indices(cur, prev) if c.is_bank else indices(cur, prev)
    if c.is_bank:
        # loans that jump at one quarter end and reverse in the next (seen only afterwards)
        mid = (cur.loans.shift(2) + cur.loans) / 2
        f["window_dress"] = (cur.loans.shift(1) / mid - 1).rolling(4, min_periods=1).max()
    out = pd.concat([cur, prev.add_prefix("p_"), f,
                     b[["imputed", "break"]], q[["available", "year_end", "fiscal"]]], axis=1)
    out["imputed"] = out["imputed"] | out["imputed"].shift(4, fill_value=False)
    out.insert(0, "key", c.key)
    out.insert(1, "country", c.country)
    out.insert(2, "sector", c.sector)
    return out


def add_relative_growth(panel: pd.DataFrame) -> pd.DataFrame:
    """Sales growth minus the country's median growth that quarter. In Pakistan nominal sales grew
    fast in 2022-24 because of inflation, which is not evidence of manipulation."""
    quarter = panel["period"].dt.to_period("Q").astype(str)
    med = panel.groupby([panel["country"], quarter])["sgi"].transform("median")
    out = panel.assign(sgi_rel=panel["sgi"] - med, sgi_med=med)
    # M-score with country-wide nominal growth (mostly inflation) taken out of the sales index
    return out.assign(m_adj=beneish(out, out["sgi"] / out["sgi_med"]))


def build_panel(banks: bool, country: str | None = None) -> pd.DataFrame:
    frames = [company_features(c).reset_index() for c in available_companies(country)
              if c.is_bank == banks]
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    need = ["loan_growth", "equity_assets"] if banks else ["m_score"]
    panel = panel.dropna(subset=need).reset_index(drop=True)
    return panel if banks else add_relative_growth(panel)
