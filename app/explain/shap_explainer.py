from __future__ import annotations

"""
SHAP Explainer

Generates SHAP explanations for model predictions.
"""

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.db.prices_repo import get_prices
from app.ml.features.build import FEATURE_GROUPS
from app.ml.features.technical import add_technical_features

logger = logging.getLogger(__name__)

# class names of the estimators SHAP explains exactly and fast
_TREES = ("tree", "forest", "xgb", "lgb", "catboost")


def _one_column_per_feature(values) -> np.ndarray:
    """SHAP answers per class for some models (a list, or a third axis); keep the last class, "up"."""
    values = np.asarray(values[-1] if isinstance(values, list) else values)
    return values[:, :, -1] if values.ndim == 3 else values


class ShapExplainer:
    """
    SHAP-based model explainer.

    Usage:
        explainer = ShapExplainer()
        result = explainer.explain(ticker="AAPL", model_id="abc123")
    """

    def __init__(self, model_path: str | None = None):
        """
        Initialize explainer.

        Args:
            model_path: A bare estimator or pipeline on disk (optional). Without it the model comes from the registry.
        """
        self.model_path = model_path

    def _load_model(self, model_id: str | None = None):
        """The object predictions are made with, so the explanation is always about the same model."""
        if self.model_path and not model_id:
            return joblib.load(self.model_path)

        from app.services.predict_service import get_model

        model = get_model(model_id)
        if model is None:
            raise ValueError(f"Model not found: {model_id}" if model_id else "No model specified")
        return model

    def explain(
        self,
        ticker: str,
        model_id: str | None = None,
        lookback: int = 500,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """
        Generate SHAP explanation for a ticker's newest day, the day a prediction is made for.

        Args:
            ticker: Stock ticker
            model_id: Model ID (uses promoted if not specified)
            lookback: Number of historical samples
            top_k: Number of top features to return

        Returns:
            Dict with SHAP values, feature values, and top features
        """
        try:
            import shap
        except ImportError:
            logger.warning("SHAP not installed")
            return {"success": False, "error": "SHAP not installed"}

        try:
            from app.services.predict_service import feature_names_of

            model = self._load_model(model_id)

            rows = get_prices(ticker, lookback)
            if not rows:
                return {"success": False, "error": f"No data for {ticker}"}

            names = feature_names_of(model) or FEATURE_GROUPS["technical"]
            X = add_technical_features(pd.DataFrame([dict(r) for r in rows])).reindex(columns=names)

            # our wrappers hold a pipeline (imputer, scaler, estimator): SHAP looks at the estimator, fed what it is fed
            pipeline = getattr(model, "model", None) or model
            steps = getattr(pipeline, "named_steps", {})
            clf = pipeline[-1] if steps else pipeline
            if len(steps) > 1:
                ready = pipeline[:-1].transform(X)
                if ready.shape[1] != len(names):  # the imputer drops columns that were empty in training
                    names = list(pipeline[:-1].get_feature_names_out())
            else:
                ready = X.fillna(0).values

            background = ready[:min(100, len(ready) - 1)] if len(ready) > 1 else ready
            kind = type(clf).__name__.lower()
            if "logistic" in kind or "linear" in kind or "ridge" in kind:
                explainer = shap.LinearExplainer(clf, background)
            elif any(t in kind for t in _TREES):
                explainer = shap.TreeExplainer(clf)
            else:
                # Fallback to KernelExplainer (slower)
                explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], background[:50])

            recent = _one_column_per_feature(explainer.shap_values(ready[-100:]))
            newest = {name: float(v) for name, v in zip(names, recent[-1])}
            values = {name: float(v) for name, v in X.iloc[-1].items() if name in newest and np.isfinite(v)}
            top = sorted(newest.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

            return {
                "success": True,
                "ticker": ticker,
                "model_id": model_id,
                "samples": len(X),
                "shap_values": newest,
                "feature_values": values,
                "top_features": [
                    {
                        "feature": name,
                        "shap_value": value,
                        "feature_value": values.get(name, 0),
                        "direction": "bullish" if value > 0 else "bearish",
                    }
                    for name, value in top
                ],
                # mean absolute SHAP over the last 100 days
                "feature_importance": {name: float(v) for name, v in zip(names, np.abs(recent).mean(axis=0))},
            }

        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}
