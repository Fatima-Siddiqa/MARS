from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_tickers_lookup():
    assert client.get("/tickers/mebl").json()["symbol"] == "MEBL"
    assert client.get("/tickers/NOPE").status_code == 404


def test_recommendation_degrades_gracefully_with_stub_agents(tmp_path, monkeypatch):
    # Hide locally refreshed official PSX prices and fundamentals. Locally MEBL may still have a
    # raw price file (technical and FX then run); in CI there is none. Either way the stub
    # agents stay unavailable, and the request must not crash.
    from app.agents.fundamentals.data import loader
    from app.ingestion import psx_eod

    monkeypatch.setattr(psx_eod, "EOD_DIR", tmp_path)
    monkeypatch.setattr(loader, "KEYED_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(loader, "STATEMENTS_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(loader, "UNIVERSE_CSV", tmp_path / "none.csv")
    body = client.get("/recommendation/MEBL").json()
    assert body["call"] in ("BUY", "HOLD", "AVOID")
    assert len(body["agent_outputs"]) == 6
    assert all(a["status"] != "error" for a in body["agent_outputs"])
    assert any(a["status"] == "unavailable" for a in body["agent_outputs"])


def test_technical_endpoint_never_crashes():
    r = client.get("/agents/technical/HBL?as_of=2026-07-14")
    assert r.status_code == 200 and r.json()["agent"] == "technical"
