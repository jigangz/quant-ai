"""The direction and volatility models of the site: one definition for the live registry (seed_demo_models), the recording
(build_demo_snapshot) and the comparison behind the choice of features (relative_features_benchmark).

Every feature is relative (returns, distance to an average, volatility of returns), because a price level or an ATR in
dollars means something else once the share has grown past what the model saw in training.
"""

from __future__ import annotations

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM", "V", "WMT"]
START = "2008-01-01"
FEATURES = {
    "direction": ["momentum", "price_position", "realized_vol"],
    "volatility": ["realized_vol"],
}
SMALL_TREES = {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8}
PARAMS = {"logistic": {}, "lightgbm": SMALL_TREES, "xgboost": SMALL_TREES}

# requests for TrainingService or POST /train; the last one per target is the one the site uses
JOBS = [
    {
        "tickers": TICKERS, "start_date": START, "label_type": target, "horizon_days": 5, "feature_groups": groups,
        "model_type": model_type, "model_params": params,
    }
    for target, groups in FEATURES.items() for model_type, params in PARAMS.items()
]
