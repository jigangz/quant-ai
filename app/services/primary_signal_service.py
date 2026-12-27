"""
Primary Signal Service — dispatcher for meta-labeling's "main model" input.

Accepts either:
  - source="strategy" + strategy_name (one of the 4 rule strategies)
  - source="model" + primary_model_id (ML model from ModelRegistry; must be
    a direction classifier — regression/vol models rejected)

Returns a (signals, strengths) tuple:
  - signals: Series[int] in {-1, 0, +1}, same length as input OHLC
  - strengths: Series[float] in [0, 1]
      = 1.0 for rules (binary triggers)
      = |proba − 0.5| × 2 for ML models (0 at chance, 1 at certainty)
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator


class PrimarySignalSpec(BaseModel):
    """Parameters describing which primary source to use."""

    source: Literal["strategy", "model"]
    strategy_name: Optional[str] = None
    strategy_params: dict[str, Any] = Field(default_factory=dict)
    primary_model_id: Optional[str] = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "PrimarySignalSpec":
        if self.source == "strategy":
            if not self.strategy_name or self.primary_model_id:
                raise ValueError(
                    "source=strategy requires exactly one of "
                    "strategy_name (given primary_model_id must be None)"
                )
        elif self.source == "model":
            if not self.primary_model_id or self.strategy_name:
                raise ValueError(
                    "source=model requires exactly one of "
                    "primary_model_id (given strategy_name must be None)"
                )
        return self


# ---- Rule strategy dispatch ----

# Older meta-models were stored with this name for the strategy.
_ALIASES = {"ma_cross": "ma_crossover"}


def canonical_strategy(name: str | None) -> str | None:
    """The name the strategy registry (GET /api/strategies) uses."""
    return _ALIASES.get(name, name)


# ---- Model loader (wrapped for monkeypatchability) ----

def _load_model_for_inference(model_id: str) -> tuple[Any, dict]:
    """Load a registered model + its metadata. Wrapped so tests can monkeypatch."""
    from app.db.model_registry import get_model_registry
    from app.services.model_cache import get_model_cache

    record = get_model_registry().get_model(model_id)
    model = get_model_cache().get(model_id) if record else None
    if model is None:
        raise ValueError(f"model {model_id!r} not found in registry")
    task = "regression" if record.label_type == "volatility" else "classification"
    return model, {"label_type": record.label_type, "task": task}


# ---- Public API ----

def generate_primary_signals(
    spec: PrimarySignalSpec,
    ohlc: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Generate primary signals + strengths aligned to ohlc's index.

    Args:
        spec: PrimarySignalSpec describing the dispatcher choice.
        ohlc: DataFrame with columns ["date", "open", "high", "low", "close", "volume"].

    Returns:
        (signals, strengths) both pd.Series with len == len(ohlc).
    """
    if spec.source == "strategy":
        from app.strategies import get_registry

        registry, name = get_registry(), canonical_strategy(spec.strategy_name)
        if name not in registry.list_strategies():
            raise ValueError(f"unknown strategy {spec.strategy_name!r}. Known: {sorted(registry.list_strategies())}")
        signals = registry.create_instance(name, spec.strategy_params).generate_signals(ohlc)
        signals = signals.reindex(ohlc.index).fillna(0).astype(int)
        strengths = pd.Series(1.0, index=ohlc.index)
        return signals, strengths

    # source == "model"
    model, metadata = _load_model_for_inference(spec.primary_model_id)
    task = metadata.get("task") or "classification"
    label_type = metadata.get("label_type") or "direction"
    if task != "classification" or label_type not in {"direction", "meta_label"}:
        raise ValueError(
            f"primary_model_id {spec.primary_model_id!r} is not a direction classifier "
            f"(task={task}, label_type={label_type}). "
            "Meta-labeling requires a direction primary."
        )
    from app.services.predict_service import align_features

    features = align_features(model, _build_features_for_model(ohlc, metadata))
    probas = model.predict_proba(features)
    if probas.ndim != 2 or probas.shape[1] < 2:
        raise ValueError("primary model predict_proba must return 2-D array with ≥2 classes")
    p_up = probas[:, 1]
    signals = pd.Series(np.where(p_up >= 0.5, 1, -1), index=ohlc.index, dtype=int)
    strengths = pd.Series(np.abs(p_up - 0.5) * 2, index=ohlc.index)
    return signals, strengths


def _build_features_for_model(ohlc: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Reuse the same feature pipeline the model was trained with."""
    from app.ml.features.technical import add_technical_features
    df = ohlc.copy()
    df = add_technical_features(df)
    feature_cols = [
        c for c in df.columns
        if c not in {"date", "open", "high", "low", "close", "volume"}
    ]
    df_features = df[feature_cols].fillna(0.0)
    return df_features
