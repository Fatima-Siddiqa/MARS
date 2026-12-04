# ruff: noqa: E501
"""Company FX exposure profiles (the statement / business-model side of the exposure estimate).

`data/fx_exposure_profiles.json` holds, per ticker: the expected direction of the exposure
(prior_sign), the economic channels behind it, the currencies that matter, and an optional block
of annual-report figures. When the annual-report block is filled, its net FX share replaces the
sign-only hypothesis as the prior the market estimate is shrunk towards.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.core.config import REPO_ROOT

PROFILE_PATH = Path(
    os.environ.get("MARS_FX_PROFILES", REPO_ROOT / "data" / "fx_exposure_profiles.json")
)
# Size of the prior when only its SIGN is known (elasticity of the stock to a 1% PKR move, in %).
# Deliberately small: it only says which way to lean when the market estimate is noisy.
SIGN_ONLY_PRIOR = 0.10
SIGN_ONLY_PRIOR_SE = 0.25  # how unsure that prior is (wide)
STATEMENT_PRIOR_SE = 0.15

ALIASES = {"LUCKY": "LUCK", "SYSTEMS": "SYS", "OGDCL": "OGDC", "SERL": "SEARL", "ENGRO": "ENGROH"}


@dataclass
class Profile:
    ticker: str
    name: str | None = None
    sector: str | None = None
    prior_sign: int = 0
    basis: str = "none"  # analyst_hypothesis | annual_report | sector_default | none
    channels: list[str] = field(default_factory=list)
    currencies: dict[str, float] = field(default_factory=lambda: {"USD": 1.0})
    statement: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ derived
    @property
    def statement_net(self) -> float | None:
        """Net foreign-currency share of the business: revenue side minus cost side, in -1..1.
        Foreign-currency debt counts on the cost side at half weight (it is a balance-sheet, not a
        flow, exposure). None unless the report discloses BOTH the revenue and the cost side: a
        missing side is unknown, not zero (an exporter with undisclosed imported costs would
        otherwise look fully long USD). A side the report shows to be negligible is entered as 0."""
        s = self.statement or {}
        rev, cost = s.get("usd_revenue_share"), s.get("usd_cost_share")
        if rev is None or cost is None:
            return None
        net = float(rev or 0.0) - float(cost or 0.0) - 0.5 * float(s.get("fx_debt_share_of_debt") or 0)
        return max(-1.0, min(1.0, net))

    @property
    def has_statement(self) -> bool:
        return self.statement_net is not None

    def prior(self) -> tuple[float, float, str]:
        """(prior exposure, prior standard error, description) used for shrinkage."""
        if self.has_statement:
            net = self.statement_net
            yr = (self.statement or {}).get("report_year")
            return net, STATEMENT_PRIOR_SE, f"annual report{f' {yr}' if yr else ''} net FX share"
        if self.prior_sign:
            return SIGN_ONLY_PRIOR * self.prior_sign, SIGN_ONLY_PRIOR_SE, "business-model hypothesis"
        return 0.0, SIGN_ONLY_PRIOR_SE, "no prior (mixed or unknown exposure)"

    @property
    def expected_sign(self) -> int:
        if self.has_statement:
            n = self.statement_net
            return 0 if abs(n) < 0.02 else (1 if n > 0 else -1)
        return int(self.prior_sign)

    def basket(self, available: list[str]) -> dict[str, float]:
        w = {c: float(v) for c, v in (self.currencies or {}).items() if c in available and v > 0}
        if not w:
            w = {"USD": 1.0} if "USD" in available else {}
        tot = sum(w.values())
        return {c: v / tot for c, v in w.items()} if tot else {}


@lru_cache(maxsize=2)
def _read(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_profiles() -> dict:
    if not PROFILE_PATH.exists():
        return {"companies": {}, "sector_defaults": {}}
    return _read(str(PROFILE_PATH), PROFILE_PATH.stat().st_mtime)


def _sector_of(ticker: str) -> str | None:
    """Sector from data/ticker_map.csv (shared with the other agents)."""
    p = REPO_ROOT / "data" / "ticker_map.csv"
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 3 and parts[0].strip().upper() == ticker:
            return parts[2].strip()
    return None


def get_profile(ticker: str) -> Profile:
    t = ALIASES.get(ticker.upper(), ticker.upper())
    data = load_profiles()
    c = data.get("companies", {}).get(t)
    if c:
        return Profile(
            ticker=t,
            name=c.get("name"),
            sector=c.get("sector"),
            prior_sign=int(c.get("prior_sign", 0)),
            basis=c.get("basis", "analyst_hypothesis"),
            channels=list(c.get("channels", [])),
            currencies=dict(c.get("currencies") or {"USD": 1.0}),
            statement=dict(c.get("statement") or {}),
        )
    sector = _sector_of(t)
    d = data.get("sector_defaults", {}).get(sector or "", {})
    return Profile(
        ticker=t,
        sector=sector,
        prior_sign=int(d.get("prior_sign", 0)),
        basis="sector_default" if d else "none",
        channels=list(d.get("channels", [])),
    )
