"""The live track record: what the server forecast, and what came of it.

A forecast is written down once per close, before anybody can know the outcome. When its days are over it is scored against
the stored prices, by the very label its model was trained on. That happens when somebody asks for the accuracy of a model;
the daily refresh of the prices (scripts/backfill_prices.py --universe live) asks for all of them.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from math import sqrt
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from app.core.settings import settings
from app.db import prediction_log
from app.db.prediction_log import PredictionLogRecord
from app.db.prices_repo import get_prices_df, newest_day

logger = logging.getLogger(__name__)

_writer = ThreadPoolExecutor(1, thread_name_prefix="track-record")
_written: dict[tuple[str, str], float] = {}


# ---- writing down ----------------------------------------------------------------------------------------------------


def write_down(label_type: str, model_id: Optional[str], ticker: str, value: float, signal: Optional[int] = None,
               as_of: Optional[str] = None) -> None:
    """Put a forecast of the live server on record. The answer neither waits for this nor fails with it."""
    if settings.ENV == "prod" and model_id:
        _writer.submit(_write_down, label_type, model_id, ticker.upper(), value, signal, as_of)


def _write_down(label_type: str, model_id: str, ticker: str, value: float, signal: Optional[int], as_of: Optional[str]) -> None:
    from app.db.model_registry import get_model_registry

    if _written.get((model_id, ticker)) == value:  # asked again before the next close
        return
    try:
        model = get_model_registry().get_model(model_id)
        if model and model.label_type == label_type and ticker in model.tickers:
            days = _barrier(model).get("timeout_days", model.horizon_days)
            made_from = pd.Timestamp(as_of or newest_day(ticker))
            prediction_log.add(PredictionLogRecord(
                model_id=model_id, ticker=ticker, label_type=label_type, as_of=made_from.date(), horizon_days=days,
                predicted_value=value, predicted_signal=signal, resolve_at=(made_from + pd.offsets.BDay(days)).tz_localize("UTC"),
            ))
        _written[model_id, ticker] = value
    except Exception as e:  # noqa: BLE001
        logger.warning("The forecast of %s for %s is not on record: %s", model_id, ticker, e)


def _barrier(model) -> dict:
    return (model.extras or {}).get("meta_label", {}).get("barrier", {})


# ---- scoring ---------------------------------------------------------------------------------------------------------


def resolve_pending(model_id: str, limit: int = 100) -> dict[str, int]:
    """Score the forecasts of a model whose days are over."""
    from app.db.model_registry import get_model_registry

    due = prediction_log.due(model_id, limit)
    prices = {ticker: get_prices_df(ticker) for ticker in {f.ticker for f in due}}
    barrier = _barrier(get_model_registry().get_model(model_id)) if any(f.label_type == "meta_label" for f in due) else {}
    scored, errors = 0, 0
    for forecast in due:
        try:
            outcome = _outcome(forecast, prices[forecast.ticker], barrier)
            if outcome:
                prediction_log.resolve(forecast, **outcome)
                scored += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("The forecast of %s for %s on %s cannot be scored: %s", model_id, forecast.ticker, forecast.as_of, e)
            errors += 1
    return {"checked": len(due), "newly_resolved": scored, "errors": errors}


def _outcome(forecast: PredictionLogRecord, prices: Optional[pd.DataFrame], barrier: dict) -> Optional[dict[str, Any]]:
    """What came of a forecast, by the label its model was trained on; None as long as days are missing."""
    if prices is None:
        return None
    at = np.flatnonzero(pd.to_datetime(prices["date"]).dt.date == forecast.as_of)
    if len(at) == 0 or at[0] + forecast.horizon_days >= len(prices):
        return None
    if forecast.label_type == "meta_label":
        return _trade(forecast, prices, int(at[0]), barrier)

    from app.ml.dataset.schemas import LabelConfig
    from app.ml.labels.registry import add_labels

    row = add_labels(prices, LabelConfig(label_type=forecast.label_type, horizon_days=forecast.horizon_days)).iloc[at[0]]
    came = float(row["future_return"])
    if forecast.label_type == "volatility":
        return {"actual_value": float(row["label"]), "actual_return": came}
    return {"actual_value": float(row["future_price"]), "actual_return": came, "is_correct": (came > 0) == (forecast.predicted_signal == 1)}


def _trade(forecast: PredictionLogRecord, prices: pd.DataFrame, at: int, barrier: dict) -> dict[str, Any]:
    """How the trade ended: at its target, at its stop or when its time was up."""
    from app.services.meta_label_service import _compute_vol_series, label_trades

    signals = pd.Series(0, index=prices.index)
    signals.iloc[at] = forecast.predicted_signal
    vol, _ = _compute_vol_series(prices, barrier["vol_source"], forecast.ticker)
    trade = label_trades(prices, signals, vol, barrier["tp_k"], barrier["sl_k"], forecast.horizon_days).iloc[0]
    close = prices["close"]
    return {
        "actual_return": float(close.iloc[at + forecast.horizon_days] / close.iloc[at] - 1),
        "realized_r": float(trade["realized_R"]),
        "is_correct": (forecast.predicted_value >= 0.5) == bool(trade["primary_direction_correct"]),
    }


# ---- the record ------------------------------------------------------------------------------------------------------


def _mean(values: Iterable) -> Optional[float]:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _yes(forecast: PredictionLogRecord) -> Optional[bool]:
    """Whether the stock rose, or the trade won."""
    if forecast.label_type == "meta_label":
        return forecast.realized_r > 0
    return forecast.actual_return > 0 if forecast.label_type == "direction" else None


def aggregate(model_id: str, window_days: int = 30) -> dict[str, Any]:
    """The score of the last days. `base_rate` is what always answering yes (it rises, take the trade) would have got."""
    rows = prediction_log.of_model(model_id, window_days)
    over = [f for f in rows if f.resolved_at]
    rs = [f.realized_r for f in over if f.realized_r is not None]
    misses = [f.actual_value - f.predicted_value for f in over if f.label_type == "volatility"]
    return {
        "total_predictions": len(rows),
        "resolved": len(over),
        "pending": len(rows) - len(over),
        "hit_rate": _mean(f.is_correct for f in over),
        "base_rate": _mean(_yes(f) for f in over),
        "avg_realized_R": _mean(rs),
        "best_R": max(rs, default=None),
        "worst_R": min(rs, default=None),
        "mae": _mean(abs(m) for m in misses),
        "rmse": sqrt(_mean(m * m for m in misses)) if misses else None,
    }


def by_ticker(model_id: str, window_days: int = 30) -> list[dict[str, Any]]:
    rows = prediction_log.of_model(model_id, window_days)
    return [
        {
            "ticker": ticker,
            "total": len(own),
            "resolved": sum(f.resolved_at is not None for f in own),
            "hit_rate": _mean(f.is_correct for f in own),
            "avg_R": _mean(f.realized_r for f in own),
        }
        for ticker in sorted({f.ticker for f in rows})
        for own in [[f for f in rows if f.ticker == ticker]]
    ]


def last_predictions(model_id: str, limit: int = 20) -> list[dict[str, Any]]:
    return [f.model_dump(mode="json") for f in prediction_log.of_model(model_id, limit=limit)]
