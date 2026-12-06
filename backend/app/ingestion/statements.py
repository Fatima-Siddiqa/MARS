"""Quarterly financial statements (supplied FYP dataset). Owner: Mariam. Feeds forensics.

Raw files are NOT committed. Unzip "Historical Data.zip" so that
`data/raw/statements/{Country}/{Balance Sheet|Income Statement|Cash Flow}/{Company}.xlsx` exists.
Override the folder with MARS_STATEMENTS_DIR.

What this module fixes: irregular file names, different row labels per country, '-' as missing,
newest-first columns, blank quarters, and Indian cash flows that are annual only.
"""
import os
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import REPO_ROOT

STATEMENTS_DIR = Path(
    os.environ.get("MARS_STATEMENTS_DIR", REPO_ROOT / "data" / "raw" / "statements")
)
SOURCE = "Company financial statements (FYP dataset, Historical Data.zip)"
# Methodology 4.2 uses 60 days when the filing date is unknown. Audited year-end accounts are due
# later than interim ones, so fiscal year-end quarters get a longer lag to avoid look-ahead.
INTERIM_LAG_DAYS, YEAR_END_LAG_DAYS = 60, 120


@dataclass(frozen=True)
class Company:
    key: str          # unique id; the PSX symbol for Pakistan
    country: str
    stem: str         # usual file stem
    sector: str
    alt: dict = field(default_factory=dict, hash=False, compare=False)  # folder -> other stem

    @property
    def is_bank(self) -> bool:
        return self.sector == "bank"

    def path(self, folder: str) -> Path:
        name = f"{self.alt.get(folder, self.stem)}.xlsx"
        folder_path = STATEMENTS_DIR / self.country / folder
        if not name.isascii() and folder_path.exists():
            # macOS zips store accents decomposed, so "Nestlé" does not match byte for byte
            for p in folder_path.iterdir():
                if unicodedata.normalize("NFC", p.name) == unicodedata.normalize("NFC", name):
                    return p
        return folder_path / name


_IS, _BS, _CF = "Income Statement", "Balance Sheet", "Cash Flow"
COMPANIES: dict[str, Company] = {c.key: c for c in [
    Company("ENGROH", "Pakistan", "ENGROH", "conglomerate"),
    Company("HBL", "Pakistan", "HBL", "bank"),
    Company("HUBC", "Pakistan", "HUBC", "power"),
    Company("LUCK", "Pakistan", "LUCKY", "materials"),
    Company("OGDC", "Pakistan", "OGDCL", "energy"),
    Company("PPL", "Pakistan", "PPL", "energy"),
    Company("PTCL", "Pakistan", "PTCL", "telecom"),
    Company("SEARL", "Pakistan", "SEARL", "health"),
    Company("SYS", "Pakistan", "SYSTEM", "technology", {_IS: "Syestem", _CF: "SYSTEMS"}),
    Company("UBL", "Pakistan", "UBL", "bank"),
    # 13 more PSX companies (Fatima, financials.zip, Dec 2026): file stem = PSX symbol
    Company("ABL", "Pakistan", "ABL", "bank"),
    Company("AKBL", "Pakistan", "AKBL", "bank"),
    Company("BAFL", "Pakistan", "BAFL", "bank"),
    Company("MCB", "Pakistan", "MCB", "bank"),
    Company("MEBL", "Pakistan", "MEBL", "bank"),   # Islamic: "financing" is in the loan rows
    Company("EFERT", "Pakistan", "EFERT", "materials"),
    Company("FFC", "Pakistan", "FFC", "materials"),
    Company("INDU", "Pakistan", "INDU", "consumer"),
    Company("MARI", "Pakistan", "MARI", "energy"),
    Company("NESTLE", "Pakistan", "NESTLE", "consumer"),
    Company("PAKT", "Pakistan", "PAKT", "consumer"),
    Company("PSO", "Pakistan", "PSO", "energy"),
    Company("SAZEW", "Pakistan", "SAZEW", "consumer"),
    Company("IN:HDFC", "India", "HDFC Bank", "bank"),
    Company("IN:ICICI", "India", "ICICI Bank", "bank"),
    Company("IN:INFY", "India", "INFOSYS", "technology"),
    Company("IN:ITC", "India", "ITC", "conglomerate"),
    Company("IN:LT", "India", "Larsen & Toubro", "conglomerate"),
    Company("IN:ONGC", "India", "ONGC", "energy"),
    Company("IN:POWERGRID", "India", "Power Grid", "power"),
    Company("IN:RELIANCE", "India", "RELIANCE", "conglomerate"),
    Company("IN:SUNPHARMA", "India", "Sun Pharmaceutical", "health"),
    Company("IN:TCS", "India", "TCS", "technology"),
    Company("MY:CIMB", "Malaysia", "CIMB Group", "bank"),
    Company("MY:DIALOG", "Malaysia", "Dialog Group", "energy"),
    Company("MY:IHH", "Malaysia", "IHH Healthcare", "health"),
    Company("MY:MAYBANK", "Malaysia", "Maybank", "bank"),
    Company("MY:NESTLE", "Malaysia", "Nestlé Malaysia", "consumer"),
    Company("MY:PETGAS", "Malaysia", "PETRONAS Gas", "energy"),
    Company("MY:PMETAL", "Malaysia", "Press Metal Aluminium", "materials"),
    Company("MY:TIMECOM", "Malaysia", "TIME dotCom", "telecom"),
    Company("MY:TM", "Malaysia", "Telekom Malaysia", "telecom"),
    Company("MY:TENAGA", "Malaysia", "Tenaga Nasional", "power"),
    Company("US:AAPL", "USA", "Apple", "technology"),
    Company("US:BAC", "USA", "Bank of America", "bank"),
    Company("US:CAT", "USA", "Caterpillar", "conglomerate"),
    Company("US:CVX", "USA", "Chevron", "energy"),
    Company("US:XOM", "USA", "Exxon Mobil", "energy"),
    Company("US:JPM", "USA", "JPMorgan Chase", "bank"),
    Company("US:JNJ", "USA", "Johnson & Johnson", "health"),
    Company("US:MSFT", "USA", "Microsoft", "technology"),
    Company("US:NEE", "USA", "NextEra Energy", "power"),
    Company("US:WMT", "USA", "Walmart", "consumer"),
]}
ALIASES = {"LUCKY": "LUCK", "SYSTEMS": "SYS", "SYSTEM": "SYS", "OGDCL": "OGDC", "SERL": "SEARL",
           "PTC": "PTCL", "ENGRO": "ENGROH"}
PSX = [k for k, c in COMPANIES.items() if c.country == "Pakistan"]

# canonical field -> row labels, first one with data wins
STOCKS = {
    "ar": ["Accounts Receivable", "Total Trade Receivables", "Receivables"],
    "inv": ["Inventory"],
    "ca": ["Total Current Assets"],
    "cash": ["Cash & Short-Term Investments", "Cash & Equivalents"],
    "ppe": ["Property, Plant & Equipment", "Net Property, Plant & Equipment"],
    "lti": ["Long-Term Investments"],
    "ta": ["Total Assets"],
    "ap": ["Accounts Payable"],
    "cl": ["Total Current Liabilities"],
    "tl": ["Total Liabilities"],
    "ltd": ["Long-Term Debt"],
    "re": ["Retained Earnings"],
    "equity": ["Shareholders' Equity"],
    # banks
    "loans": ["Gross Loans"],
    "allow": ["Allowance for Loan Losses"],
    "deposits": ["Total Deposits"],
    "stb": ["Short-Term Borrowings",
            "Short-Term Interbank Borrowing and Repurchase Agreements"],
}
FLOWS_IS = {
    "rev": ["Revenue"],
    "cogs": ["Cost of Revenue"],
    "sga": ["Selling, General & Admin", "Selling, General & Administrative"],
    "ebit": ["EBIT", "Operating Income"],
    "ni": ["Net Income"],
    "int": ["Interest Expense"],
    # banks
    "nii": ["Net Interest Income"],
    "prov": ["Provision for Loan Losses", "Provision for Credit Losses"],
    "pbt": ["Pretax Income"],
    "invgain": ["Gain (Loss) on Sale of Investments"],
}
DEP_IS = "D&A For EBITDA"
FLOWS_CF = {
    "cfo": ["Operating Cash Flow"],
    "dep": ["Depreciation & Amortization"],
    "capex": ["Capital Expenditures"],
}


def resolve(ticker: str) -> Company | None:
    t = ticker.upper()
    return COMPANIES.get(ALIASES.get(t, t))


def read_sheet(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """One xlsx -> (rows = period end ascending, columns = labels), fiscal label per period."""
    raw = pd.read_excel(path, header=None)
    label = raw[0].astype(str).str.strip()
    pos = raw.index[label == "Period Ending"]
    if len(pos) == 0:
        raise ValueError(f"No 'Period Ending' row in {path.name}")
    periods = pd.to_datetime(raw.loc[pos[0], 1:], errors="coerce")
    fiscal = raw.iloc[0, 1:].astype(str)
    keep = (periods.notna() & fiscal.ne("Current")).to_numpy()
    body = raw.loc[:, 1:].apply(pd.to_numeric, errors="coerce")
    body.index = label
    body = body[~body.index.duplicated()].loc[:, keep]
    body.columns = pd.DatetimeIndex(periods[keep])
    fiscal = pd.Series(fiscal[keep].to_numpy(), index=body.columns)
    return body.T.sort_index(), fiscal.sort_index()


def _pick(sheet: pd.DataFrame, spec: dict[str, list[str]], index) -> pd.DataFrame:
    out = {}
    for name, labels in spec.items():
        s = pd.Series(np.nan, index=sheet.index, dtype=float)
        for lab in labels:
            if lab in sheet:
                s = s.fillna(sheet[lab])
        out[name] = s
    return pd.DataFrame(out).reindex(index)


def clean(q: pd.DataFrame) -> pd.DataFrame:
    """Blank impossible values. Fiscal Q4 cash flows are derived (year minus nine months) and come
    out with the wrong sign after a reclassification, e.g. negative depreciation."""
    q = q.copy()
    q["dep"] = q["dep"].where(q["dep"] >= 0)
    q["capex"] = q["capex"].where(q["capex"] <= 0)
    return q


def load_statements(c: Company) -> pd.DataFrame:
    """Canonical quarterly frame. Flows are single-quarter values, except that cash flows are
    12-month values at fiscal year end when the source only has annual ones (`cf_annual`)."""
    bs, fiscal = read_sheet(c.path(_BS))
    inc, _ = read_sheet(c.path(_IS))
    cf, cf_fiscal = read_sheet(c.path(_CF))
    q = pd.concat([_pick(bs, STOCKS, bs.index), _pick(inc, FLOWS_IS, bs.index),
                   _pick(cf, FLOWS_CF, bs.index)], axis=1)
    q["cf_annual"] = bool(cf_fiscal.str.startswith("FY").all())
    # Depreciation: the income-statement series is cleaner than the cash-flow one, so use it when
    # it covers the company; never mix the two sources within one company.
    dep_is = inc[DEP_IS].reindex(bs.index) if DEP_IS in inc else None
    use_is = dep_is is not None and dep_is.notna().sum() >= 12
    if use_is:
        q["dep"] = dep_is
    q["dep_annual"] = q["cf_annual"] & (not use_is)
    q = clean(q)
    q["fiscal"] = fiscal.reindex(q.index)
    q["year_end"] = q["fiscal"].str.startswith("Q4")
    lag = np.where(q["year_end"], YEAR_END_LAG_DAYS, INTERIM_LAG_DAYS)
    q["available"] = q.index + pd.to_timedelta(lag, unit="D")
    q.index.name = "period"
    return q


@lru_cache(maxsize=64)
def load_cached(key: str) -> pd.DataFrame:
    return load_statements(COMPANIES[key])


def available_companies(country: str | None = None) -> list[Company]:
    return [c for c in COMPANIES.values()
            if (country is None or c.country == country) and c.path(_BS).exists()]
