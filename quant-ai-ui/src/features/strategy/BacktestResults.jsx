import { Card, CardContent } from "../../components/ui/card";
import { classForDelta, fmtDate } from "../../lib/formatters";

const money = (v) => `$${v.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
const pct = (v) => `${v.toFixed(2)}%`;

/** `result`: the answer of POST /api/strategies/{name}/backtest; its percentages are already in percent. */
export default function BacktestResults({ result }) {
  if (!result) return <div className="text-sm text-muted">Run a backtest to see results.</div>;
  const m = result.metrics;

  const tiles = [
    { label: "Total return", value: pct(m.total_return_pct), color: classForDelta(m.total_return_pct) },
    { label: "Per year", value: pct(m.annualized_return_pct), color: classForDelta(m.annualized_return_pct) },
    { label: "Sharpe ratio", value: m.sharpe_ratio?.toFixed(2) ?? "—" },
    { label: "Max drawdown", value: pct(m.max_drawdown_pct) },
    { label: "Winning trades", value: m.total_trades ? pct(m.win_rate_pct) : "—" },
    { label: "Trades", value: m.total_trades },
  ];

  return (
    <div className="space-y-3">
      <p className="text-sm text-muted">
        {result.strategy} on {result.ticker}, {fmtDate(result.start_date)} to {fmtDate(result.end_date)}:{" "}
        {money(result.initial_capital)} became{" "}
        <span className="font-medium text-foreground">{money(result.final_capital)}</span>
      </p>
      <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
        {tiles.map((t) => (
          <Card key={t.label}>
            <CardContent className="p-4">
              <p className="text-xs text-muted uppercase tracking-wider">{t.label}</p>
              <p className={`text-2xl font-bold font-mono mt-1 ${t.color || "text-foreground"}`}>{t.value}</p>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
