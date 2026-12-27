import { useModelAccuracy } from "@/api/leaderboardQueries";
import { byHeadline, headlineOf, headlineValue, tickersOf } from "@/lib/metrics";

const percent = (share) => `${Math.round(share * 100)}%`;
const ALWAYS_YES = { direction: "always up", meta_label: "every trade" };

/** How the forecasts of the last 30 days turned out, next to what always giving the same answer would have got. */
function LiveScore({ modelId, labelType }) {
  const { data, isLoading } = useModelAccuracy(modelId);
  if (isLoading) return <span className="text-muted">…</span>;
  const { resolved = 0, pending = 0, hit_rate, base_rate, mae } = data?.stats ?? {};
  if (!resolved) {
    return <span className="text-muted text-xs">{pending ? `${pending} forecasts, not over yet` : "—"}</span>;
  }
  const isVolatility = labelType === "volatility";
  return (
    <>
      <div className="tabular-nums">{isVolatility ? `±${(mae * 100).toFixed(1)} points` : percent(hit_rate)}</div>
      <div className="text-[10px] text-muted">
        {isVolatility ? `${resolved} forecasts` : `of ${resolved}, ${ALWAYS_YES[labelType]}: ${percent(base_rate)}`}
      </div>
    </>
  );
}

export default function LeaderboardTable({ models, labelType }) {
  if (!models || models.length === 0) {
    return (
      <div className="p-8 text-center text-sm text-muted bg-surface-card rounded-lg">
        No active {labelType} models trained yet.
      </div>
    );
  }
  const { label, lowerIsBetter } = headlineOf(labelType);
  return (
    <div className="overflow-x-auto bg-surface-card rounded-lg">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-[10px] uppercase tracking-wide text-muted border-b border-surface-border">
            <th className="px-3 py-2 text-left">Model</th>
            <th className="px-3 py-2 text-left">Type</th>
            <th className="px-3 py-2 text-left">Tickers</th>
            <th className="px-3 py-2 text-right">{label}{lowerIsBetter && " (lower is better)"}</th>
            <th className="px-3 py-2 text-right">{labelType === "volatility" ? "Live error (30d)" : "Live hit rate (30d)"}</th>
            <th className="px-3 py-2 text-left">Created</th>
          </tr>
        </thead>
        <tbody>
          {byHeadline(models, labelType).map((m) => (
            <tr key={m.id} className="border-b border-surface-border/50 hover:bg-surface-hover">
              <td className="px-3 py-2 font-medium">{m.name || m.id}</td>
              <td className="px-3 py-2 text-muted">{m.model_type}</td>
              <td className="px-3 py-2 text-muted">{tickersOf(m)}</td>
              <td className="px-3 py-2 text-right tabular-nums">{headlineValue(m)?.toFixed(3) ?? "—"}</td>
              <td className="px-3 py-2 text-right">
                <LiveScore modelId={m.id} labelType={labelType} />
              </td>
              <td className="px-3 py-2 text-muted text-xs">
                {(m.created_at || "").slice(0, 10)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
