# Relative features against features in dollars

10 large US stocks (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, META, JPM, V, WMT), next 5 trading days.
Trained on 2008-01-02 to 2021-04-07 (31,606 rows), scored on 2024-02-12 to 2026-12-17 (7,160 rows).

## Volatility: how much will it move?

Relative: `realized_vol`. In dollars: `ta_basic`, `volatility`. MAE is in annualized volatility (0.12 = 12 points); QLIKE is
the usual loss for volatility forecasts, lower is better. For this target "logistic" is a ridge regression.

| features | model | MAE | R2 | QLIKE |
|---|---|---|---|---|
| no model: the last 20 days again | | 0.141 | +0.05 | 0.173 |
| in dollars | logistic | 0.176 | -0.41 | 1.530 |
| in dollars | lightgbm | 0.140 | +0.16 | 0.166 |
| in dollars | xgboost | 0.142 | +0.14 | 0.168 |
| relative | logistic | 0.118 | +0.28 | 0.140 |
| relative | lightgbm | 0.117 | +0.28 | 0.140 |
| relative | xgboost | 0.118 | +0.28 | 0.140 |

## Direction: up or down?

Relative: `momentum`, `price_position`, `realized_vol`. In dollars: `ta_basic`, `momentum`, `volatility`. A log loss above the first row means the probabilities
are worse than always saying how often stocks rose in the past.

| features | model | AUC | log loss |
|---|---|---|---|
| no model: always 56%, the share of past rises | | 0.500 | 0.689 |
| in dollars | logistic | 0.492 | 0.696 |
| in dollars | lightgbm | 0.525 | 0.738 |
| in dollars | xgboost | 0.530 | 0.712 |
| relative | logistic | 0.528 | 0.692 |
| relative | lightgbm | 0.533 | 0.691 |
| relative | xgboost | 0.538 | 0.686 |

## Why

Moving averages, ATR and the standard deviation of the price are in dollars. A tree learns "a share that costs this much
does that", which stops being true once the price has grown past the training range. Returns, the distance to an average
and the volatility of returns (over a week, a month and a quarter: the inputs of a HAR model, Corsi 2009) have no such
trend. Direction stays close to a coin flip either way; it is the baseline, not the product.

Written by `python -m scripts.relative_features_benchmark`.
