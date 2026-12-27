import { fmtDate } from "@/lib/formatters";
import { headlineOf, headlineValue, tickersOf } from "@/lib/metrics";

const PREDICTS = {
  direction: "Up or down",
  volatility: "Volatility",
  meta_label: "Quality of a strategy's signals",
  xs_strong: "Rank against the S&P 500",
};

/** Every model that was trained on this ticker, whatever it predicts. */
export function ModelComparison({ ticker, models = [], currentId }) {
  return (
    <section id="models" className="mb-4">
      <h3 className="text-sm font-bold text-foreground">Models trained on {ticker}</h3>
      <p className="text-[10px] text-muted mb-2">What each one predicts and how it did on data it had not seen</p>
      {models.length === 0 ? (
        <div className="border border-surface-border rounded-md p-6 text-center text-xs text-muted">
          None yet. Forecasts for {ticker} come from a model trained on other stocks.
        </div>
      ) : (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
          {models.slice(0, 8).map((m) => {
            const strategy = m.extras?.meta_label?.primary?.strategy_name;
            return (
              <div key={m.id} className="border border-surface-border rounded-md p-2.5 text-[10px] text-muted">
                <div className="text-[11px] font-bold text-foreground">
                  {PREDICTS[m.label_type] ?? m.label_type}
                  {m.id === currentId && <span className="text-warn"> ⭐ in use</span>}
                </div>
                <div className="mt-1">
                  {m.model_type}
                  {strategy && ` on ${strategy}`}, {tickersOf(m)}
                </div>
                <div className="mt-1 text-foreground">
                  {headlineOf(m.label_type).label} {headlineValue(m)?.toFixed(3) ?? "—"}
                </div>
                <div className="mt-1">Trained {fmtDate(m.created_at)}</div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
