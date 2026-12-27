import { Button } from "../../components/ui/button";
import { Badge } from "../../components/ui/badge";
import { LoadingOverlay } from "../../components/LoadingSpinner";
import EmptyState from "../../components/EmptyState";
import ErrorState from "../../components/ErrorState";
import ConfirmDialog from "../../components/ConfirmDialog";
import { useModels, usePromoteModel, usePromotedModel } from "../../api/queries";
import { fmtDate } from "../../lib/formatters";
import { headlineOf, headlineValue, tickersOf } from "../../lib/metrics";
import { Trophy } from "lucide-react";

export default function ModelsTable() {
  const { data, isLoading, error, refetch } = useModels();
  const { data: promoted } = usePromotedModel();
  const promote = usePromoteModel();

  if (isLoading) return <LoadingOverlay label="Loading models..." />;
  if (error) return <ErrorState error={error} onRetry={refetch} />;

  const models = data?.models ?? [];
  if (models.length === 0) return <EmptyState title="No models registered" description="Finish a training run to register a model." />;

  const promotedId = promoted?.promoted_id;

  return (
    <div className="overflow-x-auto rounded-xl border border-surface-border bg-surface-card">
      {promote.error && <ErrorState error={promote.error} />}
      <table className="w-full text-sm">
        <thead className="bg-surface-muted text-xs uppercase text-muted">
          <tr>
            <th className="px-4 py-3 text-left">Model</th>
            <th className="px-4 py-3 text-left">Predicts</th>
            <th className="px-4 py-3 text-left">Type</th>
            <th className="px-4 py-3 text-left">Tickers</th>
            <th className="px-4 py-3 text-left">Trained</th>
            <th className="px-4 py-3 text-right">Score</th>
            <th className="px-4 py-3 text-right">Actions</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => {
            const mid = m.id;
            const isPromoted = mid === promotedId;
            return (
              <tr key={mid} className={`border-t border-surface-border hover:bg-surface-hover ${isPromoted ? "bg-accent/5" : ""}`}>
                <td className="px-4 py-3 font-mono text-xs">
                  {mid}
                  {isPromoted && (
                    <Badge variant="success" className="ml-2">
                      <Trophy className="h-3 w-3 mr-1" /> Promoted
                    </Badge>
                  )}
                </td>
                <td className="px-4 py-3">{m.label_type}</td>
                <td className="px-4 py-3">{m.model_type}</td>
                <td className="px-4 py-3 text-muted">{tickersOf(m)}</td>
                <td className="px-4 py-3 text-muted">{fmtDate(m.created_at)}</td>
                <td className="px-4 py-3 text-right whitespace-nowrap">
                  <span className="text-xs text-muted">{headlineOf(m.label_type).label} </span>
                  <span className="font-mono">{headlineValue(m)?.toFixed(3) ?? "—"}</span>
                </td>
                <td className="px-4 py-3 text-right">
                  {!isPromoted && m.label_type === "direction" && (
                    <ConfirmDialog
                      trigger={<Button size="sm" variant="outline">Promote</Button>}
                      title="Promote this model?"
                      description="Every up-or-down forecast on the site then comes from it, instead of the model promoted now."
                      onConfirm={() => promote.mutate(mid)}
                    />
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
