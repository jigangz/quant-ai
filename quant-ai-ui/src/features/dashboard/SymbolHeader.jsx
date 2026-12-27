import { Link } from "react-router-dom";
import { fmtDate, fmtSigned } from "@/lib/formatters";

export function SymbolHeader({ ticker, price, change = 0, changePct = 0, lastUpdate, model }) {
  return (
    <div className="flex gap-4 mb-4">
      <div className="w-[52px] h-[52px] bg-accent rounded-full flex items-center justify-center text-white text-xl font-bold flex-shrink-0">
        {ticker?.[0] ?? "?"}
      </div>
      <div className="flex-1 min-w-0">
        <h1 className="text-2xl font-bold text-foreground">{ticker}</h1>
        <div className="mt-1 flex flex-wrap items-baseline gap-2">
          <span className="text-[28px] font-bold font-mono text-foreground">{price?.toFixed(2) ?? "—"}</span>
          <span className="text-xs text-muted">USD</span>
          {price != null && (
            <span className={`text-sm ${change >= 0 ? "text-up" : "text-down"}`}>
              {fmtSigned(change, 2)} ({fmtSigned(changePct, 2)}%)
            </span>
          )}
        </div>
        <div className="text-[10px] text-muted mt-1 flex flex-wrap gap-x-3">
          {lastUpdate && <span>Close of {fmtDate(lastUpdate)}</span>}
          {model && (
            <span>
              Forecast by{" "}
              <Link to="/training" className="hover:underline text-foreground">{model.model_type}</Link>, trained{" "}
              {fmtDate(model.created_at)}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
