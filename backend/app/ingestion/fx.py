"""SBP exchange-rate ingestion for the FX Impact agent. Owner: Fatima.

Source: State Bank of Pakistan, "Bank Floating Daily Average Exchange Rates (PKR per National
Currency)" (EasyData export, long format) and the SBP archive workbook BFER_Daily_Arch.xlsx (wide
format, 27 currencies). Raw files are NOT committed (data/raw is gitignored). Put them in
`data/raw/fx/`:

    data/raw/fx/sbp_bfer_daily.csv      EasyData CSV (USD, EUR, CNY, AED)          preferred
    data/raw/fx/BFER_Daily_Arch.xlsx    archive workbook (27 currencies)           merged in

Override the folder with MARS_FX_DIR. Values are PKR per 1 unit of foreign currency, so a RISE is a
rupee DEPRECIATION. When both files have a currency, the CSV value wins and the workbook fills gaps.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.core.config import REPO_ROOT

FX_DIR = Path(os.environ.get("MARS_FX_DIR", REPO_ROOT / "data" / "raw" / "fx"))
CSV_NAME = "sbp_bfer_daily.csv"
XLSX_NAME = "BFER_Daily_Arch.xlsx"
FX_SOURCE = "State Bank of Pakistan, Bank Floating Daily Average Exchange Rates (PKR per unit)"
FX_SOURCE_URL = "https://easydata.sbp.org.pk"

# currency name in the SBP files -> ISO code
NAME_TO_CODE = {
    "australian dollar": "AUD", "bahraini dinar": "BHD", "canadian dollar": "CAD",
    "chinese yuan": "CNY", "danish krone": "DKK", "hong kong dollar": "HKD",
    "japanese yen": "JPY", "kuwaiti dinar": "KWD", "malaysian ringgit": "MYR",
    "new zealand dollar": "NZD", "norwegian krone": "NOK", "omani riyal": "OMR",
    "qatari riyal": "QAR", "singapore dollar": "SGD", "swedish krone": "SEK",
    "swiss franc": "CHF", "saudi arabian riyal": "SAR", "thai baht": "THB",
    "turkish lira": "TRY", "u.a.e. dirham": "AED", "u.k. pound sterling": "GBP",
    "u.s. dollar": "USD", "euro": "EUR",
    # spellings used by the EasyData CSV (the archive workbook uses the ones above)
    "saudi riyal": "SAR", "swedish krona": "SEK", "hon kong dollar": "HKD",
}


def _code_from_series_name(name: str) -> str | None:
    n = str(name).lower()
    for k, code in sorted(NAME_TO_CODE.items(), key=lambda kv: -len(kv[0])):
        if n.endswith(k) or f"per {k}" in n:
            return code
    return None


def parse_csv(path: Path) -> pd.DataFrame:
    """EasyData long format -> wide DataFrame (index Date, columns ISO codes)."""
    d = pd.read_csv(path, dtype=str)  # all text; values are converted below (no mixed-type warning)
    d["Date"] = pd.to_datetime(d["Observation Date"], format="%d-%b-%Y", errors="coerce")
    d["code"] = d["Series name"].map(_code_from_series_name)
    d["value"] = pd.to_numeric(d["Observation Value"], errors="coerce")
    if "Observation Status" in d:
        d = d[d["Observation Status"].fillna("Normal").str.lower() == "normal"]
    d = d.dropna(subset=["Date", "code", "value"])
    w = d.pivot_table(index="Date", columns="code", values="value", aggfunc="last")
    return w.sort_index()


def parse_archive(path: Path) -> pd.DataFrame:
    """SBP archive workbook (rows = currencies, columns = dates) -> wide DataFrame."""
    raw = pd.read_excel(path, header=None)
    hdr = next(i for i in range(len(raw)) if str(raw.iat[i, 0]).strip().lower() == "country")
    dates = pd.to_datetime(raw.iloc[hdr, 2:], errors="coerce")
    rows = {}
    for i in range(hdr + 1, len(raw)):
        code = NAME_TO_CODE.get(str(raw.iat[i, 1]).strip().lower())
        if code:
            rows[code] = pd.to_numeric(raw.iloc[i, 2:], errors="coerce").to_numpy()
    w = pd.DataFrame(rows, index=dates)
    w = w[w.index.notna()]
    w.index.name = "Date"
    return w.sort_index()


@lru_cache(maxsize=4)
def _load(files: tuple[tuple[str, float], ...]) -> pd.DataFrame | None:
    frames = []
    for path, _ in files:
        p = Path(path)
        frames.append(parse_csv(p) if p.suffix == ".csv" else parse_archive(p))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.combine_first(f)  # first file (the CSV) wins where both have a value
    out = out[~out.index.duplicated()].sort_index()
    return out.dropna(how="all")


def load_fx() -> pd.DataFrame | None:
    """Daily PKR per unit of each currency (ascending). None if no SBP file is present."""
    paths = [FX_DIR / CSV_NAME, FX_DIR / XLSX_NAME]
    files = tuple((str(p), p.stat().st_mtime) for p in paths if p.exists())
    if not files:
        return None
    df = _load(files)
    return None if df is None else df.copy()


__all__ = ["load_fx", "parse_csv", "parse_archive", "FX_SOURCE", "FX_SOURCE_URL", "FX_DIR"]
