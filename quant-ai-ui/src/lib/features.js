/**
 * What a new model learns from, per target. Relative features only: they mean the same at any share price
 * (docs/benchmarks/relative_features.md); scripts/demo_models.py holds the same lists.
 */
export const FEATURES = {
  direction: ["momentum", "price_position", "realized_vol"],
  volatility: ["realized_vol"],
};
