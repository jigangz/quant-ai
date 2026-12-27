"""Do relative features beat price levels? Writes docs/benchmarks/relative_features.md.

The models of the site (scripts/demo_models.py), trained once on relative features and once on the indicators in dollars, next
to a forecast that needs no model.

    python -m scripts.relative_features_benchmark
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

os.environ.update({"ENV": "test", "DATABASE_URL": "sqlite:///:memory:", "LOG_LEVEL": "WARNING", "REDIS_URL": ""})

import numpy as np  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

from app.backtest.metrics import calculate_regression_metrics  # noqa: E402
from app.ml.dataset.builder import DatasetBuilder  # noqa: E402
from app.ml.dataset.schemas import DatasetConfig, LabelConfig  # noqa: E402
from app.ml.features.registry import feature_registry  # noqa: E402
from app.ml.models import get_model  # noqa: E402
from scripts.demo_models import FEATURES, PARAMS, START, TICKERS  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "benchmarks" / "relative_features.md"
IN_DOLLARS = {"direction": ["ta_basic", "momentum", "volatility"], "volatility": ["ta_basic", "volatility"]}


def compare(target: str) -> tuple[list[str], object]:
    """Table rows for one target, and the dataset's metadata."""
    data = DatasetBuilder(DatasetConfig(
        tickers=TICKERS, start_date=date.fromisoformat(START),
        feature_groups=[*dict.fromkeys(IN_DOLLARS[target] + FEATURES[target])],
        label_config=LabelConfig(horizon_days=5, label_type=target),
    )).build()
    y = data.y_test

    def scores(forecast) -> str:
        if target == "volatility":
            m = calculate_regression_metrics(y, forecast)
            return f"{m['mae']:.3f} | {m['r2']:+.2f} | {m['qlike']:.3f}"
        return f"{roc_auc_score(y, forecast):.3f} | {log_loss(y, forecast):.3f}"

    if target == "volatility":
        rows = [f"| no model: the last 20 days again | | {scores(data.X_test['rv_20'])} |"]
    else:
        share = data.y_train.mean()
        rows = [f"| no model: always {share:.0%}, the share of past rises | | {scores(np.full(len(y), share))} |"]
    task = "regression" if target == "volatility" else "classification"
    for title, groups in (("in dollars", IN_DOLLARS[target]), ("relative", FEATURES[target])):
        columns = feature_registry.get_feature_names(groups)
        for model_type, params in PARAMS.items():
            model = get_model(model_type, task=task, **params)
            model.fit(data.X_train[columns], data.y_train)
            x = data.X_test[columns]
            rows.append(f"| {title} | {model_type} | {scores(model.predict(x) if task == 'regression' else model.predict_proba(x)[:, 1])} |")
    return rows, data.metadata


def main() -> None:
    volatility, meta = compare("volatility")
    direction, _ = compare("direction")
    (train_from, train_to), (test_from, test_to) = meta.train_date_range, meta.test_date_range
    groups = {target: ", ".join(f"`{g}`" for g in names) for target, names in FEATURES.items()}
    dollars = {target: ", ".join(f"`{g}`" for g in names) for target, names in IN_DOLLARS.items()}
    text = f"""# Relative features against features in dollars

{len(TICKERS)} large US stocks ({", ".join(TICKERS)}), next 5 trading days.
Trained on {train_from[:10]} to {train_to[:10]} ({meta.train_samples:,} rows), scored on {test_from[:10]} to {test_to[:10]} ({meta.test_samples:,} rows).

## Volatility: how much will it move?

Relative: {groups["volatility"]}. In dollars: {dollars["volatility"]}. MAE is in annualized volatility (0.12 = 12 points); QLIKE is
the usual loss for volatility forecasts, lower is better. For this target "logistic" is a ridge regression.

| features | model | MAE | R2 | QLIKE |
|---|---|---|---|---|
{chr(10).join(volatility)}

## Direction: up or down?

Relative: {groups["direction"]}. In dollars: {dollars["direction"]}. A log loss above the first row means the probabilities
are worse than always saying how often stocks rose in the past.

| features | model | AUC | log loss |
|---|---|---|---|
{chr(10).join(direction)}

## Why

Moving averages, ATR and the standard deviation of the price are in dollars. A tree learns "a share that costs this much
does that", which stops being true once the price has grown past the training range. Returns, the distance to an average
and the volatility of returns (over a week, a month and a quarter: the inputs of a HAR model, Corsi 2009) have no such
trend. Direction stays close to a coin flip either way; it is the baseline, not the product.

Written by `python -m scripts.relative_features_benchmark`.
"""
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
