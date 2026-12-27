"""Keeping the stored prices up to date: scripts/backfill_prices.py, upsert_prices and what /health/ready says about them."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.db import prices_repo
from app.main import app
from scripts import backfill_prices

client = TestClient(app)


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'prices.db'}")
    monkeypatch.setattr("app.db.engine._engine", engine)
    return engine


@pytest.fixture
def prices(db):
    with db.begin() as con:
        con.execute(text("create table prices (ticker text, date text, open real, high real, low real, close real, "
                         "volume integer, unique (ticker, date))"))

    def add(ticker: str, closes: dict[str, float]) -> None:
        prices_repo.upsert_prices([{"ticker": ticker, "date": day, "open": c, "high": c, "low": c, "close": c, "volume": 1}
                                   for day, c in closes.items()])

    return add


def closes(ticker: str) -> dict[str, float]:
    return {r["date"]: r["close"] for r in reversed(prices_repo.get_prices(ticker, 100))}


def test_a_day_that_is_stored_already_is_replaced(prices):
    prices("AAPL", {"2026-12-22": 100.0, "2026-12-23": 101.0})
    prices("AAPL", {"2026-12-23": 99.0, "2026-12-24": 98.0})
    assert closes("AAPL") == {"2026-12-22": 100.0, "2026-12-23": 99.0, "2026-12-24": 98.0}


# ---- readiness -----------------------------------------------------------------------------------------------------


def test_ready_says_how_far_the_prices_reach(prices):
    prices("AAPL", {"2026-12-23": 101.0, "2026-12-24": 98.0})
    assert client.get("/health/ready").json() == {"status": "ready", "prices_until": "2026-12-24"}


def test_ready_without_a_price_table(db):
    assert client.get("/health/ready").json() == {"status": "ready", "prices_until": None}


def test_not_ready_without_a_database(monkeypatch):
    monkeypatch.setattr("app.db.engine._engine", create_engine("sqlite:////no/such/folder/x.db"))
    response = client.get("/health/ready")
    assert (response.status_code, response.json()["detail"]) == (503, "database unreachable")


# ---- the refresh ---------------------------------------------------------------------------------------------------


@pytest.fixture
def refresh(prices, monkeypatch):
    """`refresh(provider)` runs the loader for the last days; `provider` holds ticker -> closes as the provider has them now."""
    def stored(tickers, since_days):
        return {t: pd.DataFrame(prices_repo.get_prices(t, 100)) for t in tickers if prices_repo.get_prices(t, 1)}

    def run(provider: dict[str, dict[str, float]], broken_reload: bool = False) -> int:
        def fetch(tickers, start, end, retries=3):
            if broken_reload and start.isoformat() < "2026-12-01":
                return None
            days = sorted({d for t in tickers for d in provider.get(t, {}) if start.isoformat() <= d < end.isoformat()})
            series = {t: [provider.get(t, {}).get(d) for d in days] for t in tickers}
            return pd.concat({t: pd.DataFrame({k: v for k in ("Open", "High", "Low", "Close", "Volume")},
                                              index=pd.to_datetime(days), dtype=float) for t, v in series.items()}, axis=1)

        class Today(date):
            @classmethod
            def today(cls):
                return cls(2026, 12, 25)

        monkeypatch.setattr(backfill_prices, "date", Today)
        monkeypatch.setattr(backfill_prices, "_fetch_batch", fetch)
        monkeypatch.setattr(backfill_prices.time, "sleep", lambda s: None)
        monkeypatch.setattr(prices_repo, "stored_days", lambda: {
            t: (date.fromisoformat(min(closes(t))), date.fromisoformat(max(closes(t)))) for t in ("AAPL", "MSFT", "GONE")
            if closes(t)})
        monkeypatch.setattr(prices_repo, "get_prices_batch", stored)
        monkeypatch.setattr("scripts.build_demo_snapshot.SITE", ["AAPL", "NEW"])
        monkeypatch.setattr(backfill_prices, "store_daily_answers", lambda: run.stored_until.append(max(closes("AAPL"))))
        monkeypatch.setattr(backfill_prices, "put_on_record", lambda: None)
        monkeypatch.setattr("sys.argv", ["backfill_prices", "--universe", "live", "--days", "5"])
        return backfill_prices.main()

    run.stored_until = []
    return run


def test_refresh_adds_the_new_days(prices, refresh):
    prices("AAPL", {"2026-06-01": 100.0, "2026-12-22": 110.0})
    prices("GONE", {"2026-06-01": 50.0})  # stopped trading: nothing new to add
    now = {"2026-06-01": 100.0, "2026-12-22": 110.0, "2026-12-24": 111.0}
    assert refresh({"AAPL": now}) == 0
    assert closes("AAPL") == now
    assert closes("GONE") == {"2026-06-01": 50.0}
    assert refresh.stored_until == ["2026-12-24"]  # the ranking is made after the prices are in


def test_refresh_leaves_no_hole_after_a_long_break(prices, refresh):
    """Also when only a part of the stocks was refreshed the last time."""
    prices("AAPL", {"2026-06-01": 100.0, "2026-12-24": 111.0})
    prices("MSFT", {"2026-06-01": 200.0, "2026-06-11": 201.0})
    now = {"2026-06-01": 200.0, "2026-06-11": 201.0, "2026-09-01": 205.0, "2026-12-24": 211.0}
    assert refresh({"AAPL": {"2026-06-01": 100.0, "2026-12-24": 111.0}, "MSFT": now}) == 0
    assert closes("MSFT") == now


def test_refresh_loads_a_stock_the_site_shows_for_the_first_time(prices, refresh):
    prices("AAPL", {"2026-06-01": 100.0, "2026-12-22": 110.0})
    now = {"2026-06-01": 10.0, "2026-09-01": 11.0, "2026-12-24": 12.0}
    assert refresh({"AAPL": {"2026-12-22": 110.0}, "NEW": now}) == 0
    assert closes("NEW") == now


def test_refresh_loads_a_stock_whole_after_a_split(prices, refresh):
    """Two for one: the provider halves every older price; keeping the stored ones would look like a crash of 50%."""
    prices("AAPL", {"2026-06-01": 100.0, "2026-12-22": 110.0})
    halved = {"2026-06-01": 50.0, "2026-12-22": 55.0, "2026-12-24": 56.0}
    assert refresh({"AAPL": halved}) == 0
    assert closes("AAPL") == halved


def test_refresh_keeps_the_old_series_when_loading_it_whole_fails(prices, refresh):
    before = {"2026-06-01": 100.0, "2026-12-22": 110.0}
    prices("AAPL", before)
    refresh({"AAPL": {"2026-06-01": 50.0, "2026-12-22": 55.0, "2026-12-24": 56.0}}, broken_reload=True)
    assert closes("AAPL") == before


# ---- the forecasts of the day ------------------------------------------------------------------------------------------


def test_every_model_is_asked_for_its_stocks(monkeypatch, caplog):
    """In the pace the site allows, and one failing answer does not stop the others."""
    asked, waited = [], []

    def site(request: httpx.Request) -> httpx.Response:
        if len(asked) == 2 and not waited:
            return httpx.Response(429, headers={"Retry-After": "17"})
        asked.append((request.url.path, json.loads(request.content or "{}")))
        if request.url.path == "/models":
            return httpx.Response(200, json={"models": [
                {"id": "up", "label_type": "direction", "tickers": ["AAPL", "MSFT"]}, {"id": "vol", "label_type": "volatility", "tickers": ["AAPL"]},
                {"id": "trade", "label_type": "meta_label", "tickers": ["AAPL"]}, {"id": "rank", "label_type": "xs_strong", "tickers": ["AAPL"]}]})
        if request.url.path.endswith("/accuracy"):
            return httpx.Response(200, json={"stats": {"total_predictions": 4, "resolved": 1}})
        return httpx.Response(500 if request.url.path == "/predict/volatility" else 200, json={"success": True})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real(**kwargs, transport=httpx.MockTransport(site)))
    monkeypatch.setattr(backfill_prices.time, "sleep", waited.append)
    with caplog.at_level("INFO"):
        backfill_prices.put_on_record()
    assert waited == [17]
    assert asked[1:5] == [
        ("/predict", {"ticker": "AAPL", "model_id": "up"}), ("/predict", {"ticker": "MSFT", "model_id": "up"}),
        ("/predict/volatility", {"ticker": "AAPL", "model_id": "vol"}), ("/api/signal-score", {"ticker": "AAPL", "meta_model_id": "trade"})]
    assert [path for path, _ in asked[5:]] == ["/models/up/accuracy", "/models/vol/accuracy", "/models/trade/accuracy"]
    assert "Asked 3 models for 3 forecasts. On record in the last 30 days: 12, scored 3" in caplog.text
