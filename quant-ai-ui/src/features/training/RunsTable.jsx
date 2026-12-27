import { useRuns } from "../../api/queries";
import { Badge } from "../../components/ui/badge";
import { LoadingOverlay } from "../../components/LoadingSpinner";
import EmptyState from "../../components/EmptyState";
import ErrorState from "../../components/ErrorState";
import { fmtDatetime } from "../../lib/formatters";
import { headlineOf, headlineValue, tickersOf } from "../../lib/metrics";

const STATUS_VARIANT = { completed: "success", failed: "destructive", running: "info", pending: "warning" };

export default function RunsTable() {
  const { data, isLoading, error, refetch } = useRuns(20);
  if (isLoading) return <LoadingOverlay label="Loading runs..." />;
  if (error) return <ErrorState error={error} onRetry={refetch} />;
  const runs = data?.runs ?? [];
  if (runs.length === 0) return <EmptyState title="No runs yet" description="Train a model to see runs here." />;

  return (
    <div className="overflow-x-auto rounded-xl border border-surface-border bg-surface-card">
      <table className="w-full text-sm">
        <thead className="bg-surface-muted text-xs uppercase text-muted">
          <tr>
            <th className="px-4 py-3 text-left">Run</th>
            <th className="px-4 py-3 text-left">Predicts</th>
            <th className="px-4 py-3 text-left">Type</th>
            <th className="px-4 py-3 text-left">Tickers</th>
            <th className="px-4 py-3 text-left">Status</th>
            <th className="px-4 py-3 text-left">Started</th>
            <th className="px-4 py-3 text-right">Score</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.job_id} className="border-t border-surface-border hover:bg-surface-hover">
              <td className="px-4 py-3 font-mono text-xs" title={r.job_id}>{r.job_id.slice(0, 8)}</td>
              <td className="px-4 py-3">{r.label_type}</td>
              <td className="px-4 py-3">{r.model_type}</td>
              <td className="px-4 py-3 text-muted">{tickersOf(r)}</td>
              <td className="px-4 py-3">
                <Badge variant={STATUS_VARIANT[r.status] || "secondary"} title={r.error}>{r.status}</Badge>
              </td>
              <td className="px-4 py-3 text-muted">{fmtDatetime(r.started_at)}</td>
              <td className="px-4 py-3 text-right whitespace-nowrap">
                <span className="text-xs text-muted">{headlineOf(r.label_type).label} </span>
                <span className="font-mono">{headlineValue(r)?.toFixed(3) ?? "—"}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
