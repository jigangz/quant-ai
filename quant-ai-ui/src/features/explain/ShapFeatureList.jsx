import { fmtSigned } from "../../lib/formatters";

/** Bars for SHAP values: [{ name, value, note }]. `signed`: green pushes the forecast up, red pushes it down. */
export default function ShapFeatureList({ features, signed = false, message }) {
  if (!features?.length) {
    return <p className="text-sm text-muted">{message || "No SHAP data available."}</p>;
  }
  const widest = Math.max(...features.map((f) => Math.abs(f.value)), 1e-9);

  return (
    <div className="space-y-3">
      {features.map(({ name, value, note }) => (
        <div key={name}>
          <div className="flex justify-between text-sm mb-1.5">
            <span className="font-mono font-medium text-foreground">
              {name}
              {note && <span className="font-normal text-muted"> = {note}</span>}
            </span>
            <span className="text-muted tabular-nums">{signed ? fmtSigned(value, 4) : value.toFixed(4)}</span>
          </div>
          <div className="h-2 bg-surface-muted rounded-full overflow-hidden">
            <div
              className={`h-full ${!signed ? "bg-accent" : value >= 0 ? "bg-up" : "bg-down"}`}
              style={{ width: `${(Math.abs(value) / widest) * 100}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
