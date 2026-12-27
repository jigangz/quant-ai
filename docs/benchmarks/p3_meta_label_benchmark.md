# Meta-labeling benchmark

**Run date**: 2026-12-27T12:44:33+00:00
**Primary**: rsi_strategy (rule-based, default params)
**Barrier**: TP = 2 × σ, SL = 1 × σ, timeout = 5 days, σ = daily volatility of the last 20 days
**CV**: Purged K-Fold, n_splits=5, embargo=1% (López de Prado, *Advances in Financial Machine Learning*, ch. 7)
**Data window**: 730 days yfinance daily bars
**Meta-model**: XGBoost classifier, default params

## Per-ticker results

| ticker | events | balance (✓/✗) | CV AUC (μ±σ) | precision@50% | E[R\|trade] | hit-rate | folds | time |
|---|---|---|---|---|---|---|---|---|
| AAPL | 491 | 197/294 | 0.618 ± 0.052 | 0.512 | +0.359 | 0.512 | 5 | 4.25s |
| MSFT | 493 | 156/337 | 0.511 ± 0.047 | 0.187 | -0.446 | 0.187 | 5 | 1.48s |
| GOOGL | 464 | 178/286 | 0.500 ± 0.099 | 0.428 | +0.224 | 0.428 | 5 | 1.08s |

## How to read this

- One row of training data is one signal of the strategy, labelled by what the trade would have hit first: its target (+2R), its stop (-1R) or the time limit. The barriers are multiples of the stock's daily volatility at that moment.
- With a target twice as far away as the stop, a trade breaks even at one win in three. A hit rate below one half is normal.
- E[R | trade] is what the trades the meta-model would have taken made on average, in multiples of the risk, before costs.
- An AUC around 0.5 means the model cannot tell good signals from bad ones. A few hundred signals per stock cannot settle a difference of a few hundredths: see the spread over the folds.
