"""The live track record: a forecast is written down before its outcome is known and scored when its days are over."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from app.db import prediction_log
from app.db.model_registry import LocalModelRegistry, ModelRecord
from app.db.prediction_log import PredictionLogRecord
from app.db.prices_repo import upsert_prices
from app.services.accuracy_service import aggregate, by_ticker, last_predictions, resolve_pending

BARRIER = {"tp_k": 2.0, "sl_k": 1.0, "timeout_days": 5, "vol_source": "realized_sigma"}


@pytest.fixture
def market():
    """Store closes of a stock nobody else uses, one per weekday; returns its name and its days."""

    def store(closes) -> tuple[str, list[str]]:
        ticker = f"T{uuid4().hex[:8]}".upper()
        days = [str(d.date()) for d in pd.bdate_range("2026-01-05", periods=len(closes))]
        upsert_prices([{"ticker": ticker, "date": d, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1}
                       for d, c in zip(days, map(float, closes))])
        return ticker, days

    return store


@pytest.fixture
def forecast():
    """Put a forecast on record that was made from the close of a day."""

    def put(ticker: str, as_of: str, value: float, signal: int | None = None, label_type: str = "direction", model_id: str = "") -> str:
        model_id = model_id or f"model_{uuid4().hex[:8]}"
        prediction_log.add(PredictionLogRecord(
            model_id=model_id, ticker=ticker, label_type=label_type, as_of=as_of, horizon_days=5, predicted_value=value,
            predicted_signal=signal, resolve_at=datetime.now(timezone.utc) - timedelta(days=1)))
        return model_id

    return put


def _only(model_id: str) -> PredictionLogRecord:
    [row] = prediction_log.of_model(model_id)
    return row


RISING = 100 * 1.01 ** np.arange(40)


@pytest.mark.parametrize("closes,signal,right", [(RISING, 1, True), (RISING, -1, False), (RISING[::-1], -1, True), (RISING[::-1], 1, False)])
def test_a_direction_is_right_when_the_stock_went_there(market, forecast, closes, signal, right):
    ticker, days = market(closes)
    model = forecast(ticker, days[20], 0.6, signal)
    assert resolve_pending(model) == {"checked": 1, "newly_resolved": 1, "errors": 0}
    row = _only(model)
    assert row.is_correct is right
    assert row.actual_return == pytest.approx(closes[25] / closes[20] - 1)
    assert row.actual_value == pytest.approx(closes[25])


def test_the_horizon_is_counted_in_trading_days(market, forecast):
    """Five closes have to follow, whatever the calendar says."""
    ticker, days = market(RISING)
    known, open_ = forecast(ticker, days[-6], 0.6, 1), forecast(ticker, days[-5], 0.6, 1)
    assert resolve_pending(known)["newly_resolved"] == 1
    assert resolve_pending(open_) == {"checked": 1, "newly_resolved": 0, "errors": 0}
    assert aggregate(open_)["pending"] == 1


def test_a_volatility_is_compared_with_the_days_that_followed(market, forecast):
    closes = 100 * np.cumprod(1 + np.random.default_rng(3).normal(0, 0.02, 40))
    ticker, days = market(closes)
    model = forecast(ticker, days[20], 0.25, label_type="volatility")
    resolve_pending(model)
    came = np.std(np.diff(closes[20:26]) / closes[20:25], ddof=1) * np.sqrt(252)
    row = _only(model)
    assert row.actual_value == pytest.approx(came)
    assert row.is_correct is None
    assert aggregate(model)["mae"] == pytest.approx(abs(came - 0.25))
    assert aggregate(model)["hit_rate"] is None


@pytest.mark.parametrize("move,score,realized_r,right", [(1.06, 0.7, 2.0, True), (0.94, 0.7, -1.0, False), (0.94, 0.3, -1.0, True)])
def test_a_trade_is_scored_by_its_target_and_its_stop(market, forecast, monkeypatch, move, score, realized_r, right):
    """The stock moves about 1% a day, then 6% at once: a buy reaches its target or its stop."""
    closes = 100 * np.cumprod(np.r_[1, np.tile([1.01, 0.99], 13), move, np.ones(8)])
    ticker, days = market(closes)
    model = forecast(ticker, days[26], score, 1, "meta_label")
    registry = type("Registry", (), {"get_model": lambda self, _id: ModelRecord(
        name="m", model_type="xgboost", tickers=[ticker], feature_groups=[], label_type="meta_label", extras={"meta_label": {"barrier": BARRIER}})})
    monkeypatch.setattr("app.db.model_registry._registry_instance", registry())
    assert resolve_pending(model)["newly_resolved"] == 1
    row = _only(model)
    assert (row.realized_r, row.is_correct) == (realized_r, right)
    assert aggregate(model)["avg_realized_R"] == realized_r


def test_the_score_stands_next_to_what_always_saying_up_would_have_got(market, forecast):
    ticker, days = market(RISING)
    model = ""
    for day, signal in zip(days[20:24], [1, 1, -1, 1]):
        model = forecast(ticker, day, 0.6, signal, model_id=model)
    resolve_pending(model)
    stats = aggregate(model)
    assert (stats["resolved"], stats["hit_rate"], stats["base_rate"]) == (4, 0.75, 1.0)
    assert by_ticker(model) == [{"ticker": ticker, "total": 4, "resolved": 4, "hit_rate": 0.75, "avg_R": None}]
    assert {p["as_of"] for p in last_predictions(model)} == set(days[20:24])


def test_the_first_forecast_for_a_close_stands(market, forecast):
    ticker, days = market(RISING)
    model = forecast(ticker, days[20], 0.6, 1)
    forecast(ticker, days[20], 0.1, -1, model_id=model)
    assert _only(model).predicted_value == 0.6


def test_a_database_without_the_table_reads_as_an_empty_record(monkeypatch):
    monkeypatch.setattr(prediction_log, "engine", create_engine("sqlite://"))
    assert resolve_pending("anything")["checked"] == 0
    assert aggregate("anything")["total_predictions"] == 0


# ---- what goes on record -----------------------------------------------------------------------------------------------


class _AtOnce:
    """Stands in for the background thread, which would see an empty database when that is in memory, as on GitHub."""

    def submit(self, job, *args):
        job(*args)


@pytest.fixture
def live(monkeypatch, tmp_path, market):
    """The live server with one model: ask it to write a forecast down, then read the record."""
    from app.core.settings import settings
    from app.services import accuracy_service

    ticker, days = market(RISING)
    registry = LocalModelRegistry()
    registry.models_file = tmp_path / "models.json"
    model = ModelRecord(name="m", model_type="xgboost", tickers=[ticker], feature_groups=["momentum"], horizon_days=5)
    registry.insert_model(model)
    monkeypatch.setattr("app.db.model_registry._registry_instance", registry)
    monkeypatch.setattr(settings, "ENV", "prod")
    monkeypatch.setattr(accuracy_service, "_writer", _AtOnce())

    def ask(value=0.6, ticker=ticker, label_type="direction", **more):
        accuracy_service.write_down(label_type, model.id, ticker, value, 1, **more)
        return prediction_log.of_model(model.id)

    return ask, ticker, days


def test_a_forecast_is_written_down_once_per_close(live):
    ask, ticker, days = live
    [row] = ask()
    assert (row.ticker, str(row.as_of), row.horizon_days, row.predicted_signal) == (ticker, days[-1], 5, 1)
    assert row.resolve_at.date() == (pd.Timestamp(days[-1]) + pd.offsets.BDay(5)).date()
    assert len(ask()) == 1
    upsert_prices([{"ticker": ticker, "date": "2026-06-01", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}])
    assert [str(r.as_of) for r in ask(0.7)] == ["2026-06-01", days[-1]]


def test_only_what_a_model_was_trained_for_goes_on_record(live, market):
    ask, *_ = live
    assert ask(ticker=market(RISING)[0]) == []
    assert ask(label_type="volatility") == []


def test_a_developers_computer_keeps_no_record(live, monkeypatch):
    monkeypatch.setattr("app.core.settings.settings.ENV", "dev")
    assert live[0]() == []


def test_a_broken_database_does_not_reach_the_answer(live, monkeypatch, caplog):
    monkeypatch.setattr(prediction_log, "add", lambda record: 1 / 0)
    assert live[0]() == []
    assert "is not on record: division by zero" in caplog.text
