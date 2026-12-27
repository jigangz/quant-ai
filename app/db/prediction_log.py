"""What the live server forecast, and what came of it: one row per model, stock and close.

The table: scripts/migrate_create_prediction_log.sql. A database without it reads as an empty record.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.db.engine import engine

_FORECAST = ["model_id", "ticker", "label_type", "as_of", "horizon_days", "predicted_value", "predicted_signal",
             "predicted_at", "resolve_at"]
_OUTCOME = ["actual_value", "actual_return", "is_correct", "realized_r", "resolved_at"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionLogRecord(BaseModel):
    model_id: str
    ticker: str
    label_type: Literal["direction", "volatility", "meta_label"]
    as_of: date  # the close it was made from
    horizon_days: int  # trading days
    predicted_value: float
    predicted_signal: Optional[int] = None
    predicted_at: datetime = Field(default_factory=_now)
    resolve_at: datetime  # there is no outcome before this

    actual_value: Optional[float] = None
    actual_return: Optional[float] = None
    is_correct: Optional[bool] = None
    realized_r: Optional[float] = None
    resolved_at: Optional[datetime] = None


def add(record: PredictionLogRecord) -> None:
    """Write a forecast down; the first one for a close stands."""
    with engine.begin() as con:
        con.execute(text(f"insert into prediction_log ({', '.join(_FORECAST)}) values ({', '.join(':' + c for c in _FORECAST)}) "
                         "on conflict (model_id, ticker, as_of) do nothing"),
                    record.model_dump(mode="json", include=set(_FORECAST)))


def resolve(record: PredictionLogRecord, **outcome) -> None:
    row = record.model_copy(update=outcome | {"resolved_at": _now()}).model_dump(mode="json")
    with engine.begin() as con:
        con.execute(text(f"update prediction_log set {', '.join(f'{c} = :{c}' for c in _OUTCOME)} "
                         "where model_id = :model_id and ticker = :ticker and as_of = :as_of"),
                    {c: row[c] for c in ("model_id", "ticker", "as_of", *_OUTCOME)})


def _rows(where: str, **values) -> list[PredictionLogRecord]:
    try:
        with engine.connect() as con:
            rows = con.execute(text(f"select {', '.join(_FORECAST + _OUTCOME)} from prediction_log where {where}"), values)
            return [PredictionLogRecord(**r) for r in rows.mappings()]
    except DBAPIError:
        return []


def due(model_id: str, limit: int = 100) -> list[PredictionLogRecord]:
    """Forecasts whose outcome may be known by now."""
    return _rows("model_id = :model_id and resolved_at is null and resolve_at <= :now order by resolve_at limit :limit",
                 model_id=model_id, now=_now().isoformat(), limit=limit)


def of_model(model_id: str, days: int = 365, limit: int = 1000) -> list[PredictionLogRecord]:
    """The forecasts of the last days, newest first."""
    return _rows("model_id = :model_id and predicted_at >= :since order by predicted_at desc limit :limit",
                 model_id=model_id, since=(_now() - timedelta(days=days)).isoformat(), limit=limit)
