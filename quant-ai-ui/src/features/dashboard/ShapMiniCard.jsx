import { fmtSigned } from "@/lib/formatters";

/** The three features that moved this forecast most. SHAP values are in the model's own units, not percent. */
export function ShapMiniCard({ features }) {
  const top = (features ?? []).slice(0, 3);
  const widest = Math.max(...top.map((f) => Math.abs(f.contribution)), 1e-9);
  return (
    <div className="bg-surface border border-surface-border rounded-md p-3">
      <div className="text-[9px] uppercase tracking-wide text-muted mb-2">📊 SHAP Top 3</div>
      {top.length === 0 && <div className="text-xs text-muted">No SHAP values for this model</div>}
      <div className="flex flex-col gap-1">
        {top.map((f) => (
          <div key={f.name} className="flex items-center gap-1.5 text-[10px]">
            <span className="w-24 text-foreground truncate" title={f.description ?? f.name}>{f.name}</span>
            <div className="flex-1 h-2.5 bg-surface-muted rounded">
              <div
                className={`h-full rounded ${f.contribution >= 0 ? "bg-up" : "bg-down"}`}
                style={{ width: `${(Math.abs(f.contribution) / widest) * 100}%` }}
              />
            </div>
            <span className="w-12 text-right font-mono text-foreground">{fmtSigned(f.contribution)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
