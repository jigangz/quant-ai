"""The back-test of a stored model against answers worked out by hand.

The price table answers newest first. The engine used to take returns from that order, which ran the market backwards.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import BacktestEngine, BacktestRequest

FREE = {"enable_costs": False, "enable_slippage": False, "signal_threshold": 0.5}


def _closes(seed: int, n: int = 260) -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-01", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n))), index=days)


class _Model:
    """Goes long on the days `rule` picks; it sees one feature, the 5-day average."""

    feature_names = ["ma_5"]

    def __init__(self, rule, **metadata):
        self.rule, self.metadata = rule, SimpleNamespace(**metadata)

    def predict_proba(self, X):
        up = np.asarray(self.rule(X), dtype=float)
        return np.column_stack([1 - up, up])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


@pytest.fixture
def run(monkeypatch):
    def _run(prices: dict[str, pd.Series], model: _Model, **request):
        def rows(ticker, limit=30):
            close = prices[ticker]
            frame = pd.DataFrame({"date": close.index, "open": close, "high": close, "low": close, "close": close, "volume": 1e6})
            return frame.iloc[::-1].head(limit).to_dict("records")

        monkeypatch.setattr("app.backtest.engine.get_prices", rows)
        monkeypatch.setattr(BacktestEngine, "load_model", lambda self, model_id: model)
        engine = BacktestEngine()
        monkeypatch.setattr(engine.registry, "get_model", lambda model_id: SimpleNamespace(tickers=list(prices)))
        result = engine.run(BacktestRequest(model_id="m", **{**FREE, **request}))
        assert result.success, result.error
        return result

    return _run


def test_always_long_is_buy_and_hold(run):
    close = _closes(1)
    result = run({"AAPL": close}, _Model(lambda X: np.ones(len(X))))
    traded = close[pd.Timestamp(result.start_date):pd.Timestamp(result.end_date)]
    assert result.n_trades == 1
    assert result.equity_curve[-1] == pytest.approx(traded.iloc[-1] / traded.iloc[0])


def test_a_signal_earns_the_next_day_not_its_own(run):
    close = _closes(2)
    change = close.pct_change()
    average = close.rolling(5).mean()
    today_up = {round(v, 9) for v in average[change > 0]}
    result = run({"AAPL": close}, _Model(lambda X: [round(v, 9) in today_up for v in X["ma_5"]]))
    days = change[pd.Timestamp(result.start_date):pd.Timestamp(result.end_date)]
    earned = (days.shift(1) > 0).astype(float) * days
    assert result.equity_curve[-1] == pytest.approx((1 + earned).prod())


def test_only_days_the_model_has_not_seen(run):
    prices = {"AAPL": _closes(3)}
    model = _Model(lambda X: np.ones(len(X)), test_start_date="2025-07-01")
    assert run(prices, model).start_date == "2025-07-01"
    assert run(prices, model, start_date="2025-03-03").start_date == "2025-03-03"


def test_tickers_are_weighted_once_and_matched_by_date(run):
    prices = {"AAPL": _closes(4), "MSFT": _closes(5)[60:]}  # MSFT was listed later
    result = run(prices, _Model(lambda X: np.ones(len(X))))
    daily = pd.DataFrame({t: c.pct_change() for t, c in prices.items()})
    first_msft = prices["MSFT"].index[4]
    daily.loc[daily.index < first_msft, "MSFT"] = 0.0
    daily = daily[pd.Timestamp(result.start_date):pd.Timestamp(result.end_date)]
    assert result.benchmark_curve[-1] == pytest.approx((1 + daily.mean(axis=1)).drop(daily.index[0]).prod() * (1 + daily.iloc[0].mean()))
    assert result.ticker_results[0].total_return == pytest.approx(daily["AAPL"].iloc[1:].sum())
