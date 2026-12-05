"""Price files survive an interrupted refresh (atomic writes + self-repair)."""
import pandas as pd

from app.ingestion import psx_eod


def test_empty_symbol_file_is_rebuilt_from_cached_days(tmp_path, monkeypatch):
    monkeypatch.setattr(psx_eod, "EOD_DIR", tmp_path)
    (tmp_path / "symbols").mkdir()
    for d in ("2026-12-01", "2026-12-02"):
        (tmp_path / f"{d}.Z").write_bytes(b"x")
    rows = {
        "2026-12-01": pd.DataFrame({"date": [pd.Timestamp("2026-12-01")] * 2,
                                    "symbol": ["AAA", "BBB"], "close": [10.0, 20.0]}),
        "2026-12-02": pd.DataFrame({"date": [pd.Timestamp("2026-12-02")] * 2,
                                    "symbol": ["AAA", "BBB"], "close": [11.0, 21.0]}),
    }
    monkeypatch.setattr(psx_eod, "parse_day", lambda p: rows[p.stem].copy())
    psx_eod._write([rows["2026-12-01"], rows["2026-12-02"]])
    assert not list(tmp_path.glob("symbols/*.tmp"))       # atomic: no temp files left
    psx_eod.symbol_path("AAA").write_text("")              # simulate a killed mid-write

    assert psx_eod.repair() == ["AAA"]
    df = psx_eod.load_symbol("AAA")
    assert list(df["close"]) == [10.0, 11.0]
    assert psx_eod.repair() == []                         # healthy files are left alone
