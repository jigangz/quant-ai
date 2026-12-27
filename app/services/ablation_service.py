"""
Ablation Service — V4 P5 FE-ENH-4

Trains 6 models (3 targets × 2 feature sets) using existing training
infrastructure and returns a delta matrix. Default params for fair
comparison — Optuna would obscure feature contribution.
"""

from __future__ import annotations

import time
from typing import Any
import logging

logger = logging.getLogger(__name__)


def _validate_feature_groups(groups: list[str]) -> None:
    """A group the feature registry does not know would add no column, and the comparison would show a false 0.000."""
    from app.ml.features.registry import feature_registry

    for g in groups:
        if g not in feature_registry.list_groups():
            raise ValueError(f"unknown_feature_set:{g}")


def _train_target(req):
    from app.services.training_service import TrainingService
    return TrainingService().train(req)


def _train_direction_or_vol(ticker, label_type, feature_groups, horizon_days, model_type):
    from app.services.training_service import TrainRequest
    req = TrainRequest(
        tickers=[ticker],
        feature_groups=feature_groups,
        horizon_days=horizon_days,
        label_type=label_type,
        model_type=model_type,
        search_mode="none",  # NO Optuna — fair comparison
        save_model=True,
    )
    return _train_target(req)


def _train_meta(ticker, feature_groups, horizon_days, model_type):
    from app.services.meta_label_service import (
        MetaLabelTrainRequest, train_meta_label_model,
    )
    from app.services.primary_signal_service import PrimarySignalSpec
    req = MetaLabelTrainRequest(
        ticker=ticker,
        primary=PrimarySignalSpec(source="strategy", strategy_name="rsi_strategy"),
        tp_k=2.0, sl_k=1.0, timeout_days=horizon_days,
        vol_source="realized_sigma",
        cv_n_splits=5, cv_embargo_pct=0.01,
        model_type=model_type,
        lookback_days=730,
        feature_group=feature_groups,  # str | list[str] after P5 extension
    )
    return train_meta_label_model(req)


_PRIMARY_METRIC = {"direction": "auc", "volatility": "qlike", "meta_label": "auc_mean"}


def _opt_float(metrics: dict, key: str) -> float | None:
    """float(value) when present, None when absent — an absent metric must
    never masquerade as a real 0.0 score (P6-1 honest-ablation fix)."""
    v = metrics.get(key)
    return float(v) if v is not None else None


def _extract_metrics(target: str, result) -> dict[str, float | None]:
    """Pull the relevant metrics from a training result into a flat dict."""
    if target == "meta_label":
        cv = result.get("cv_metrics", {}) if isinstance(result, dict) else {}
        return {
            "auc_mean": _opt_float(cv, "auc_mean"),
            "precision_at_50": _opt_float(cv, "precision_at_50"),
        }
    metrics = getattr(result, "metrics", None) or {}
    if target == "direction":
        return {
            "auc": _opt_float(metrics, "test_auc"),
            "f1": _opt_float(metrics, "test_f1"),
        }
    if target == "volatility":
        return {
            "qlike": _opt_float(metrics, "test_qlike"),
            "r2": _opt_float(metrics, "test_r2"),
            "mae": _opt_float(metrics, "test_mae"),
        }
    return {}


def _model_id(target: str, result) -> str:
    if target == "meta_label":
        return result.get("model_id", "?") if isinstance(result, dict) else "?"
    return getattr(result, "model_id", "?")


def run_ablation(
    *,
    ticker: str,
    targets: list[str],
    feature_sets: list[dict[str, Any]],
    horizon_days: int = 5,
    model_type: str = "xgboost",
) -> dict[str, Any]:
    if not targets or not feature_sets:
        raise ValueError("targets and feature_sets must each have ≥1 element")

    for fs in feature_sets:
        _validate_feature_groups(fs["groups"])

    t0 = time.time()
    matrix: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in targets}

    for target in targets:
        for fs in feature_sets:
            try:
                if target == "meta_label":
                    res = _train_meta(ticker, fs["groups"], horizon_days, model_type)
                else:
                    res = _train_direction_or_vol(
                        ticker, target, fs["groups"], horizon_days, model_type
                    )
                metrics = _extract_metrics(target, res)
                cell = {"model_id": _model_id(target, res), **metrics}
                matrix[target][fs["name"]] = cell
            except Exception as e:
                logger.warning("ablation cell %s × %s failed: %s", target, fs["name"], e)
                matrix[target][fs["name"]] = {"error": str(e), "model_id": None}

    # Compute deltas relative to feature_sets[0]
    baseline_name = feature_sets[0]["name"]
    for target in targets:
        primary_metric = _PRIMARY_METRIC[target]
        baseline = matrix[target].get(baseline_name, {})
        baseline_val = baseline.get(primary_metric)
        if baseline_val is None:
            continue
        for fs in feature_sets[1:]:
            cell = matrix[target].get(fs["name"], {})
            if "error" in cell or cell.get(primary_metric) is None:
                continue
            cell[f"delta_{primary_metric}"] = cell[primary_metric] - baseline_val

    summary = _build_summary(matrix, targets, feature_sets)

    return {
        "ticker": ticker,
        "matrix": matrix,
        "summary": summary,
        "feature_sets_used": feature_sets,
        "model_type": model_type,
        "horizon_days": horizon_days,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _build_summary(matrix, targets, feature_sets) -> dict[str, Any]:
    """Which target gains most from the second feature set, in words."""
    if len(feature_sets) < 2:
        return {"helps_most": None, "interpretation": "Need ≥2 feature sets to compare."}
    base, more = feature_sets[0]["name"], feature_sets[1]["name"]
    gains = {}
    for target in targets:
        primary = _PRIMARY_METRIC[target]
        delta = matrix[target].get(more, {}).get(f"delta_{primary}")
        if delta is not None:
            gains[target] = -delta if primary == "qlike" else delta  # QLIKE is a loss: lower is better
    if not gains:
        return {"helps_most": None, "interpretation": "No deltas computed."}
    best = max(gains, key=gains.get)
    listed = ", ".join(f"{t} {v:+.3f}" for t, v in gains.items())
    said = f"'{more}' helps {best} most" if gains[best] > 0 else f"'{more}' helps no target"
    return {"helps_most": best if gains[best] > 0 else None,
            "interpretation": f"{said}, compared with '{base}' (gain in each target's own metric: {listed})."}
