"""
Volatility Prediction Service — V4 Pivot Phase 2.

Wraps a regression model trained with label_type='volatility' to produce
forward-looking realized volatility estimates for a ticker.

Usage:
    from app.services.volatility_predict_service import predict_volatility
    result = predict_volatility(ticker="AAPL", model_id="xgboost_vol_AAPL_v1")
"""

from __future__ import annotations

import logging
from typing import Optional

from app.services.predict_service import PredictionService, align_features, get_model

logger = logging.getLogger(__name__)

# Reuse feature builder from classification service (same TA pipeline).
_feature_builder = PredictionService()


def _choose_model(ticker: str, model_id: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """(id, label type) of the asked model, else of a volatility model: the promoted one, then the newest for the ticker."""
    from app.db.model_registry import get_model_registry
    from app.services.model_cache import get_model_cache

    registry = get_model_registry()
    asked = model_id or get_model_cache().get_promoted()[0]
    record = registry.get_model(asked) if asked else None
    if model_id:
        return model_id, record.label_type if record else None
    if record and record.label_type == "volatility":
        return record.id, record.label_type
    found = registry.list_models(label_type="volatility", ticker=ticker) or registry.list_models(label_type="volatility")
    return (found[0].id, "volatility") if found else (None, None)


def predict_volatility(
    ticker: str,
    model_id: Optional[str] = None,
    horizon_days: int = 5,
) -> dict:
    """Predict forward-looking realized volatility for a ticker.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL").
        model_id: Specific model ID, or None for the promoted volatility model, else the newest one.
        horizon_days: Horizon for which vol was trained (metadata pass-through).

    Returns:
        dict with keys:
            success: bool
            ticker: str
            predicted_volatility: float (annualized stdev, e.g., 0.25 = 25%)
            model_id: str
            model_label_type: str
            horizon_days: int
            annualized: bool
        On error: {"success": False, "error": <msg>, "ticker": ticker}
    """
    model_id, label_type = _choose_model(ticker, model_id)
    model = get_model(model_id) if model_id else None
    if model is None:
        return {
            "success": False,
            "error": (
                "No volatility model available. Train one with "
                "label_type='volatility' then promote, or pass an explicit model_id."
            ),
            "ticker": ticker,
        }

    # A classifier would answer with its 0/1 as if it were a volatility.
    model_label_type = label_type or getattr(model, "label_type", None)
    if model_label_type not in (None, "volatility"):
        return {
            "success": False,
            "error": (
                f"Model label_type is '{model_label_type}', not 'volatility'. "
                f"Use /predict for direction models."
            ),
            "ticker": ticker,
        }

    # Build the most-recent feature row via the shared TA pipeline.
    X = _feature_builder._build_features(ticker)
    if X is None or len(X) == 0:
        return {
            "success": False,
            "error": f"Could not build features for {ticker}",
            "ticker": ticker,
        }

    try:
        # Regression output: single scalar per row (annualized vol if trained so).
        raw_pred = model.predict(align_features(model, X))
        predicted_vol = float(raw_pred[-1]) if hasattr(raw_pred, "__len__") else float(raw_pred)

        return {
            "success": True,
            "ticker": ticker,
            "model_id": model_id,
            "predicted_volatility": predicted_vol,
            "model_label_type": model_label_type or "volatility",
            "horizon_days": horizon_days,
            "annualized": True,
        }

    except Exception as e:
        logger.error(f"Volatility prediction failed for {ticker}: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e),
            "ticker": ticker,
        }


# V4 P5: prediction_log write helper. Non-blocking — log failures must
# not break a prediction response.
def _write_prediction_log(
    *,
    ticker: str,
    model_id: str,
    model_type: str,
    horizon_days: int,
    predicted_value: float,
    feature_group: str,
) -> None:
    try:
        from datetime import datetime, timedelta, timezone
        from app.db.prediction_log import PredictionLogRecord, get_prediction_log_repo

        repo = get_prediction_log_repo()
        now = datetime.now(timezone.utc)
        repo.insert(
            PredictionLogRecord(
                model_id=model_id,
                ticker=ticker,
                label_type="volatility",
                horizon_days=horizon_days,
                predicted_value=float(predicted_value),
                predicted_signal=None,
                predicted_extras={"feature_group": feature_group, "model_type": model_type},
                resolve_at=now + timedelta(days=horizon_days),
            )
        )
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(
            "prediction_log write failed (non-blocking): %s", e
        )
