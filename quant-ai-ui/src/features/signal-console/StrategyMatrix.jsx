import { useMetaLabelModels } from "@/api/signalQueries";
import { fmtSigned } from "@/lib/formatters";
import { META_STRATEGIES, metaOf } from "@/lib/metrics";

function Cell({ ticker, strategy, model, onSelect, onTrain }) {
  if (!model) {
    return (
      <td className="px-2 py-2">
        <button
          type="button"
          onClick={() => onTrain?.({ ticker, strategy })}
          className="w-full text-[10px] text-muted hover:text-accent border border-dashed border-surface-border rounded px-1 py-2"
        >
          — Train meta
        </button>
      </td>
    );
  }
  const { auc, expectedR } = metaOf(model);
  const variant = auc == null ? "neutral" : auc < 0.5 ? "warn" : auc >= 0.6 ? "good" : "neutral";
  const bg = variant === "warn" ? "bg-warn/10" : variant === "good" ? "bg-up/10" : "bg-surface";
  return (
    <td className="px-2 py-2">
      <button
        type="button"
        data-cell
        data-variant={variant}
        onClick={() => onSelect({ ticker, strategy, model_id: model.model_id })}
        className={`w-full text-xs rounded px-2 py-2 text-left ${bg} hover:ring-1 hover:ring-accent/50`}
      >
        <div className="font-medium">AUC {auc?.toFixed(2) ?? "—"}{variant === "warn" ? " ⚠" : ""}</div>
        <div className="text-[10px] text-muted">E[R] {fmtSigned(expectedR, 2)}</div>
      </button>
    </td>
  );
}

function TickerRow({ ticker, strategies, onSelect, onTrain }) {
  const { data = [] } = useMetaLabelModels(ticker);
  // the API lists the newest model first, and the newest one counts
  const byStrategy = Object.fromEntries([...data].reverse().map((m) => [metaOf(m).strategy, m]));
  return (
    <tr>
      <td className="px-3 py-2 text-sm font-medium text-foreground border-r border-surface-border">{ticker}</td>
      {strategies.map((s) => (
        <Cell
          key={s}
          ticker={ticker}
          strategy={s}
          model={byStrategy[s]}
          onSelect={onSelect}
          onTrain={onTrain}
        />
      ))}
    </tr>
  );
}

export default function StrategyMatrix({ tickers, strategies = META_STRATEGIES, onSelect, onTrain }) {
  if (!tickers || tickers.length === 0) {
    return (
      <div className="p-6 text-sm text-muted text-center bg-surface-muted rounded-lg">
        Select one or more tickers from the watchlist above.
      </div>
    );
  }
  return (
    <div className="overflow-x-auto bg-surface-muted rounded-lg">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-[10px] uppercase tracking-wide text-muted border-b border-surface-border">
            <th className="px-3 py-2 text-left">Ticker</th>
            {strategies.map((s) => <th key={s} className="px-2 py-2 text-left">{s}</th>)}
          </tr>
        </thead>
        <tbody>
          {tickers.map((t) => (
            <TickerRow key={t} ticker={t} strategies={strategies} onSelect={onSelect} onTrain={onTrain} />
          ))}
        </tbody>
      </table>
    </div>
  );
}
