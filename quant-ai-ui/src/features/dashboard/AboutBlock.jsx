import { headlineOf, headlineValue, tickersOf } from "@/lib/metrics";

/** Where the forecast comes from, in one sentence, from the model's own record. */
export function AboutBlock({ ticker, modelMeta: m }) {
  if (!m) return null;
  const score = headlineValue(m);
  return (
    <p className="text-[11px] text-muted leading-relaxed mb-4">
      The forecast for {ticker} comes from the {m.model_type} model trained on daily data of {tickersOf(m)}
      {m.train_samples > 0 && ` (${m.train_samples.toLocaleString("en-US")} training rows)`}, with {m.n_features} features
      {m.feature_groups?.length > 0 && ` from ${m.feature_groups.join(", ")}`}.
      {score != null && ` ${headlineOf(m.label_type).label} ${score.toFixed(3)}`}
      {score != null && m.label_type === "direction" && ", where 0.5 is a coin flip"}
      {score != null && "."}
    </p>
  );
}
