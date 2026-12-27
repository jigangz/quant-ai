import { useQuery } from "@tanstack/react-query";
import { useMetaLabelModels } from "@/api/signalQueries";
import { getMarket, postSignalScore } from "@/api/client";
import { metaOf } from "@/lib/metrics";

const [W, H, DAYS] = [120, 28, 7];

/** What the ticker's meta-label model would have thought of a buy signal on each of the last seven trading days. */
function useRecentScores(ticker, modelId) {
  return useQuery({
    queryKey: ["meta-sparkline", ticker, modelId],
    queryFn: async () => {
      const bars = await getMarket(ticker, DAYS);
      return Promise.all(
        [...bars].reverse().map(({ date }) =>
          postSignalScore({ ticker, meta_model_id: modelId, signal: 1, timestamp: date })
            .then((r) => r.reliability_score ?? null)
            .catch(() => null)
        )
      );
    },
    enabled: !!modelId,
    staleTime: 5 * 60_000,
  });
}

export default function MetaSparkline({ ticker }) {
  const { data: models = [] } = useMetaLabelModels(ticker);
  const model = models[0];
  const { data: scores = [] } = useRecentScores(ticker, model?.model_id);
  const known = scores.filter((v) => v != null);
  if (!model || known.length === 0) return null;

  const min = Math.min(...known, 0.4);
  const range = Math.max(...known, 0.7) - min;
  const points = scores
    .map((v, i) => v != null && `${(i * (W - 6)) / (DAYS - 1) + 3},${H - 3 - ((v - min) / range) * (H - 6)}`)
    .filter(Boolean)
    .join(" ");

  return (
    <div className="mb-4 flex items-center gap-2 text-[10px] text-muted">
      <span>How reliable a {metaOf(model).strategy} buy signal would have been, last {DAYS} trading days:</span>
      <svg width={W} height={H} className="overflow-visible shrink-0">
        <polyline points={points} fill="none" stroke="rgb(var(--color-up))" strokeWidth="1.5" />
      </svg>
      <span className="font-mono text-foreground">{known.at(-1).toFixed(2)}</span>
    </div>
  );
}
