import { usePredictedVolatility, useModelsForTickerByLabelType } from "@/api/queries";

// Forward-looking realized volatility from the newest volatility model trained on this ticker.

function formatPct(x) {
  if (x == null || Number.isNaN(x)) return "—";
  return `${(x * 100).toFixed(1)}%`;
}

function bandForVol(vol) {
  // Rough bands for annualized realized vol (equities).
  if (vol == null) return { label: "—", color: "text-muted" };
  if (vol < 0.15) return { label: "Low volatility", color: "text-up" };
  if (vol < 0.30) return { label: "Moderate volatility", color: "text-foreground" };
  if (vol < 0.50) return { label: "High volatility", color: "text-warn" };
  return { label: "Very high volatility", color: "text-down" };
}

export function VolatilityCard({ ticker, horizonDays = 5 }) {
  // Is there a volatility model for this ticker at all?
  const modelsQ = useModelsForTickerByLabelType(ticker, "volatility");
  const model = modelsQ.data?.[0];
  const predQ = usePredictedVolatility(model && ticker, model?.id, horizonDays);

  const vol = predQ.data?.success ? predQ.data.predicted_volatility : null;
  const band = bandForVol(vol);

  return (
    <section id="volatility" className="rounded-lg border border-surface-border bg-surface p-4 mb-4">
      <h3 className="text-sm font-bold text-foreground mb-2">
        📊 Predicted volatility, next {horizonDays} trading days, annualized
      </h3>

      {modelsQ.isLoading || predQ.isLoading ? (
        <div className="text-sm text-muted py-4">Loading…</div>
      ) : !model ? (
        <EmptyState ticker={ticker} />
      ) : predQ.data?.success ? (
        <ResultView
          vol={vol}
          band={band}
          modelName={model.name}
          modelMetrics={model.metrics}
        />
      ) : (
        <div className="text-xs text-down py-2">
          {predQ.data?.error ?? predQ.error?.message ?? "Prediction failed"}
        </div>
      )}
    </section>
  );
}

function EmptyState({ ticker }) {
  return (
    <div className="text-xs text-muted py-3 border border-dashed border-surface-border rounded px-3">
      No volatility model has been trained on {ticker} yet. "Pick or train a model" below can train one.
    </div>
  );
}

function ResultView({ vol, band, modelName, modelMetrics }) {
  const mae = modelMetrics?.test_mae;
  return (
    <div>
      <div className="flex items-baseline gap-3">
        <span className="text-3xl font-bold text-foreground">{formatPct(vol)}</span>
        <span className={`text-sm font-medium ${band.color}`}>{band.label}</span>
      </div>
      <div className="text-[11px] text-muted mt-2 flex items-center gap-2 flex-wrap">
        {modelName && (
          <span>
            Source: <span className="font-mono">{modelName}</span>
          </span>
        )}
        {mae != null && (
          <span>· off by {(mae * 100).toFixed(0)} points on average on days it had not seen</span>
        )}
      </div>
    </div>
  );
}
