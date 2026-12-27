/** The number a model is judged by, per prediction target. */
const HEADLINE = {
  direction: { key: "test_auc", label: "Test AUC" },
  volatility: { key: "test_qlike", label: "Test QLIKE", lowerIsBetter: true },
  meta_label: { key: "cv_auc_mean", label: "CV AUC" },
  xs_strong: { key: "test_rank_ic", label: "Test rank IC" },
};

export const headlineOf = (labelType) => HEADLINE[labelType] ?? HEADLINE.direction;

/** That number for one model, or null when it was not measured. */
export const headlineValue = (model) => model.metrics?.[headlineOf(model.label_type).key] ?? null;

/** Best first; models without the number come last. */
export function byHeadline(models, labelType) {
  const { lowerIsBetter } = headlineOf(labelType);
  const rank = (m) => {
    const value = headlineValue(m);
    return value == null ? -Infinity : lowerIsBetter ? -value : value;
  };
  return [...models].sort((a, b) => rank(b) - rank(a));
}

/** The strategies a meta-label model can judge; the fourth one needs sentiment data, which is not collected. */
export const META_STRATEGIES = ["ma_crossover", "rsi_strategy", "bollinger_breakout"];

/** Of a meta-label model: the strategy it judges, its cross-validated AUC, and the average result (in R) of its trades. */
export function metaOf(model) {
  const { primary, cv } = model.extras?.meta_label ?? {};
  return {
    strategy: primary?.strategy_name,
    auc: cv?.metrics?.auc_mean ?? model.metrics?.cv_auc_mean ?? null,
    expectedR: cv?.metrics?.expected_R_when_trade ?? null,
  };
}

export const tickersOf = ({ tickers = [] }) => (tickers.length > 6 ? `${tickers.length} tickers` : tickers.join(", "));
