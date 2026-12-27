"""Numbers the site shows: strategy back-tests, paper-trading fills, news rows."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.trading.engine import reset_matching_engine
from app.trading.portfolio import reset_portfolio_manager

client = TestClient(app)


def _backtest(monkeypatch, closes: list[float], **body) -> dict:
    prices = pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=len(closes)).astype(str), "close": closes})
    monkeypatch.setattr("app.api.strategies.get_prices_df", lambda ticker, limit=500: prices)
    ask = {"ticker": "AAPL", "parameters": {"fast_period": 2, "slow_period": 5}, **body}
    response = client.post("/api/strategies/ma_crossover/backtest", json=ask)
    assert response.status_code == 200, response.text
    return response.json()


def test_backtest_invests_the_whole_capital(monkeypatch):
    """Flat, then up 1% a day: the strategy is long for the rise and earns about the rise, not a single share of it."""
    closes = [100.0] * 20 + [100.0 * 1.01 ** i for i in range(1, 41)]
    free = _backtest(monkeypatch, closes, transaction_cost_bps=0)
    assert free["metrics"]["total_return_pct"] == pytest.approx((closes[-1] / closes[20] - 1) * 100, abs=2)
    assert free["metrics"]["total_trades"] == 1


def test_backtest_charges_each_side_once(monkeypatch):
    closes = [100.0] * 20 + [100.0 * 1.01 ** i for i in range(1, 41)]
    free, paid = (_backtest(monkeypatch, closes, transaction_cost_bps=bps)["final_capital"] for bps in (0, 10))
    assert free - paid == pytest.approx(0.001 * (100_000 + free), rel=0.02)


def test_paper_orders_fill_at_the_last_close(monkeypatch):
    monkeypatch.setattr("app.db.prices_repo.get_prices", lambda s, limit=30: [{"close": 345.67}] if s == "AAPL" else [])

    class NoData:
        def fetch(self, *a, **k):
            return pd.DataFrame(columns=["date", "close"])

    monkeypatch.setattr("app.providers.get_market_provider", NoData)
    reset_portfolio_manager()
    reset_matching_engine()
    order = {"symbol": "AAPL", "side": "buy", "order_type": "market", "quantity": 2}
    assert client.post("/api/trading/orders", json=order).json()["order"]["fill_price"] == 345.67
    assert client.get("/api/trading/portfolio").json()["positions"][0]["current_price"] == 345.67
    assert client.post("/api/trading/orders", json={**order, "symbol": "NOPE"}).status_code == 400


def test_news_rows_may_lack_columns(tmp_path, monkeypatch):
    from sqlalchemy import create_engine

    from app.db import news_repo

    monkeypatch.setattr(news_repo, "engine", create_engine(f"sqlite:///{(tmp_path / 'news.db').as_posix()}"))
    monkeypatch.setattr(news_repo, "_table_ready", False)
    news_repo.upsert_news([{"ticker": "AAPL", "date": "2026-12-24", "headline": "h", "url": "u", "source": "s"}])
    assert news_repo.get_news("AAPL")[0]["category"] is None


def test_a_paper_order_can_be_gated_by_a_meta_model(monkeypatch):
    monkeypatch.setattr("app.db.prices_repo.get_prices", lambda s, limit=30: [{"close": 100.0}])
    monkeypatch.setattr("app.services.signal_scoring_service.score_signal", lambda r: {
        "reliability_score": 0.6, "sizing_hint": {"half_kelly_fraction": 0.1, "cap": 0.25}})
    reset_portfolio_manager()
    reset_matching_engine()
    order = {"symbol": "AAPL", "side": "buy", "order_type": "market", "quantity": 10, "meta_model_id": "m"}
    weak, good = (client.post("/api/trading/orders", json={**order, "score_threshold": t}).json() for t in (0.7, 0.5))
    assert (weak["success"], weak["order"]["status"]) == (False, "rejected")
    assert (good["success"], good["order"]["quantity"]) == (True, 4)


def test_live_ticks_stay_near_the_real_price():
    from app.trading.websocket import PriceGenerator

    ticks = PriceGenerator({"AAPL": 345.67}.get)
    for _ in range(50):
        update = ticks.tick(["AAPL", "NOPE"])
        assert list(update) == ["AAPL"] and abs(update["AAPL"].price - 345.67) < 15
