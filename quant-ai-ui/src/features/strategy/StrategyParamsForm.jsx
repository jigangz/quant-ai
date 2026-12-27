import { useState } from "react";
import { Button } from "../../components/ui/button";
import { Input } from "../../components/ui/input";
import { Label } from "../../components/ui/label";
import ErrorState from "../../components/ErrorState";
import { useStrategy, useStrategyBacktest } from "../../api/queries";

const FIELD = "h-9 w-full rounded-md border border-surface-border bg-surface-muted px-3 text-sm text-foreground";

/** One input for a parameter of the strategy's JSON schema. */
function Field({ name, def, value, onChange }) {
  if (def.enum) {
    return (
      <select id={name} value={value} onChange={(e) => onChange(e.target.value)} className={FIELD}>
        {def.enum.map((v) => <option key={v} value={v}>{v}</option>)}
      </select>
    );
  }
  if (def.type === "boolean") {
    return (
      <input id={name} type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} className="block my-2.5 h-4 w-4" />
    );
  }
  if (def.type === "string") return <Input id={name} value={value} onChange={(e) => onChange(e.target.value)} />;
  return (
    <Input
      id={name}
      type="number"
      step={def.type === "integer" ? 1 : "any"}
      min={def.minimum}
      max={def.maximum}
      value={value ?? ""}
      onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
    />
  );
}

/** Mount it with `key={name}`: the changed values belong to one strategy. */
export default function StrategyParamsForm({ name, ticker, onTicker, onResult }) {
  const { data: strategy, isLoading, error } = useStrategy(name);
  const [changed, setChanged] = useState({});
  const backtest = useStrategyBacktest();

  if (isLoading) return <div className="text-sm text-muted">Loading parameters...</div>;
  if (error) return <ErrorState error={error} />;

  const properties = Object.entries(strategy?.parameters_schema?.properties ?? {});
  const parameters = { ...Object.fromEntries(properties.map(([key, def]) => [key, def.default])), ...changed };
  const needsSentiment = strategy?.required_columns?.includes("sentiment_score");

  const run = (e) => {
    e.preventDefault();
    backtest.mutate({ name, payload: { ticker, parameters } }, { onSuccess: onResult });
  };

  return (
    <form onSubmit={run} className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <Label htmlFor="ticker">Ticker</Label>
          <Input id="ticker" value={ticker} onChange={(e) => onTicker(e.target.value.toUpperCase())} />
        </div>
        {properties.map(([key, def]) => (
          <div key={key}>
            <Label htmlFor={key}>{def.title ?? key}</Label>
            <Field name={key} def={def} value={parameters[key]} onChange={(v) => setChanged({ ...changed, [key]: v })} />
            {def.description && <p className="text-xs text-muted mt-1">{def.description}</p>}
          </div>
        ))}
      </div>
      {needsSentiment && (
        <p className="text-xs text-warn">This strategy needs a daily sentiment score, which this deployment does not collect.</p>
      )}
      <Button type="submit" disabled={backtest.isPending || needsSentiment}>
        {backtest.isPending ? "Running..." : "Run Backtest"}
      </Button>
      {backtest.error && <ErrorState error={backtest.error} />}
    </form>
  );
}
