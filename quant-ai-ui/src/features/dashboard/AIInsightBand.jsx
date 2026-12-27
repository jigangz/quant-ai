import { PredictionCard } from "./PredictionCard";
import { AgentSummaryCard } from "./AgentSummaryCard";
import { ShapMiniCard } from "./ShapMiniCard";

const GRID = "grid grid-cols-1 md:grid-cols-[1fr_1.5fr_1.2fr] gap-2.5 mb-4";

export function AIInsightBand({ data, isLoading = false, error = null, onRetry }) {
  if (isLoading) {
    return (
      <div data-testid="ai-band-skeleton" className={GRID}>
        <div className="h-32 bg-surface-muted rounded animate-pulse" />
        <div className="h-32 bg-surface-muted rounded animate-pulse" />
        <div className="h-32 bg-surface-muted rounded animate-pulse" />
      </div>
    );
  }
  if (error) {
    return (
      <div className="bg-down/10 border border-down/30 rounded p-4 mb-4 text-sm">
        No AI analysis: {error.message}
        <button className="text-accent underline ml-2" onClick={onRetry}>Retry</button>
      </div>
    );
  }
  if (!data) return null;
  return (
    <div className={GRID}>
      <PredictionCard
        prediction={data.prediction}
        probability={data.probability}
        confidence={data.confidence}
        horizon={data.model_horizon_days}
      />
      <AgentSummaryCard summary={data.summary} />
      <ShapMiniCard features={data.top_features} />
    </div>
  );
}
