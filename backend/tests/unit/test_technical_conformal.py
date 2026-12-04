import numpy as np
import pandas as pd

from app.agents.technical import conformal


def _block(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    y = np.where(z > 0.5, 2, np.where(z < -0.5, 0, 1))
    p = np.full((n, 3), 1 / 3)
    return z, p, y


def test_split_conformal_covers_about_ninety_percent_on_fresh_data():
    z, p, y = _block(seed=1)
    cf = conformal.fit(z, p, y)
    zt, pt, _ = _block(seed=2)
    lo, hi = conformal.interval_z(cf, pt)
    cov = np.mean((zt >= lo) & (zt <= hi))
    assert 0.87 <= cov <= 0.93
    assert abs(cf["q"] - 1.645) < 0.15  # ~ the normal 90% half-width


def test_range_is_in_percent_and_scales_with_volatility():
    z, p, y = _block()
    cf = conformal.fit(z, p, y)
    calm = conformal.range_pct(cf, np.array([1 / 3] * 3), 0.02)
    wild = conformal.range_pct(cf, np.array([1 / 3] * 3), 0.08)
    assert calm["low_pct"] < 0 < calm["high_pct"]
    assert wild["high_pct"] - wild["low_pct"] > 3 * (calm["high_pct"] - calm["low_pct"])
    assert calm["coverage_target"] == 0.9


def test_missing_conformal_or_volatility_gives_no_range():
    assert conformal.range_pct(None, np.array([1 / 3] * 3), 0.05) is None
    z, p, y = _block()
    assert conformal.range_pct(conformal.fit(z, p, y), np.array([1 / 3] * 3), None) is None


def test_vol_20d_matches_label_scaling():
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))))
    v = conformal.vol_20d(close)
    assert 0.03 < v < 0.06  # 1% daily x sqrt(20) ~ 4.5%
    assert conformal.vol_20d(close.head(10)) is None


def test_volatility_groups_fix_coverage_for_calm_and_volatile_rows():
    # residual spread NOT proportional to vol: calm rows have relatively fat residuals
    rng = np.random.default_rng(5)
    n = 8000
    vol = rng.uniform(0.02, 0.2, n)
    scale = np.where(vol < 0.065, 2.0, np.where(vol > 0.155, 0.6, 1.0))
    z = rng.standard_normal(n) * scale
    y = np.ones(n, int)
    p = np.tile([0.0, 1.0, 0.0], (n, 1))
    half = n // 2
    cf = conformal.fit(z[:half], p[:half], y[:half], vol=vol[:half])
    lo, hi = conformal.interval_z(cf, p[half:], vol[half:])
    zt, vt = z[half:], vol[half:]
    inside = (zt >= lo) & (zt <= hi)
    g = conformal.group_of(vt, cf["vol_edges"])
    for k in range(4):
        assert 0.85 <= inside[g == k].mean() <= 0.95
    single = np.abs(zt - conformal.centre(cf, p[half:])) <= cf["q"]
    assert single[g == 0].mean() < 0.85  # one width for all under-covers the calm group
