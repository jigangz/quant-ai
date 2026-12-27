import { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import { useQueries } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { loadWatchlist, addTicker } from "@/lib/watchlist";
import { directionOf } from "@/lib/direction";
import { fmtPct, fmtPrice, classForDelta } from "@/lib/formatters";
import { getMarket } from "@/api/client";
import { useAgentTechnical } from "@/api/queries";

const FORECAST = {
  up: { text: "↗ Bullish", color: "text-up" },
  down: { text: "↘ Bearish", color: "text-down" },
};

export function RightRailWatchlist({ currentTicker }) {
  const [tickers, setTickers] = useState(loadWatchlist);
  const [adding, setAdding] = useState(false);
  const [newTicker, setNewTicker] = useState("");
  const { data: ai, isLoading } = useAgentTechnical(currentTicker);
  const quotes = useQueries({
    queries: tickers.map((t) => ({ queryKey: ["market", t, 2], queryFn: () => getMarket(t, 2), staleTime: 60_000 })),
  });

  useEffect(() => {
    if (!currentTicker) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setTickers((prev) => (prev.includes(currentTicker) ? prev : addTicker(currentTicker)));
  }, [currentTicker]);

  const handleAdd = (e) => {
    e.preventDefault();
    if (!newTicker.trim()) return;
    setTickers(addTicker(newTicker.trim().toUpperCase()));
    setNewTicker("");
    setAdding(false);
  };

  const forecast = FORECAST[directionOf(ai?.prediction)];

  return (
    <aside className="bg-surface-muted border-t lg:border-t-0 lg:border-l border-surface-border p-3 lg:sticky lg:top-0 self-start lg:h-screen overflow-y-auto">
      <div className="flex justify-between items-center mb-2">
        <h3 className="text-xs font-bold text-foreground">Watchlist</h3>
        <button aria-label="add" onClick={() => setAdding(true)} className="text-muted hover:text-foreground">
          <Plus size={14} />
        </button>
      </div>

      {adding && (
        <form onSubmit={handleAdd} className="mb-2">
          <input
            type="text"
            value={newTicker}
            onChange={(e) => setNewTicker(e.target.value)}
            autoFocus
            placeholder="Ticker (e.g. NVDA)"
            className="w-full px-2 py-1 text-xs bg-surface border border-surface-border rounded focus:outline-none"
          />
        </form>
      )}

      <div className="space-y-0.5 mb-3">
        {tickers.map((t, i) => {
          const [last, before] = quotes[i].data ?? [];
          const change = last && before ? last.close / before.close - 1 : null;
          return (
            <Link
              key={t}
              to={`/dashboard?ticker=${t}`}
              className={`grid grid-cols-[1fr_auto_4rem] gap-2 py-1 px-1 text-xs rounded hover:bg-surface ${t === currentTicker ? "bg-surface border border-surface-border" : ""}`}
            >
              <span className="text-foreground font-medium">{t}</span>
              <span className="font-mono text-foreground">{fmtPrice(last?.close)}</span>
              <span className={`font-mono text-right ${classForDelta(change)}`}>{fmtPct(change)}</span>
            </Link>
          );
        })}
      </div>

      {currentTicker && (
        <div className="border-t border-surface-border pt-3">
          <div className="text-[10px] text-muted">
            AI forecast for {currentTicker}, next {ai?.model_horizon_days ?? 5} trading days
          </div>
          {isLoading ? (
            <div className="text-xs text-muted mt-1">Loading...</div>
          ) : (
            <div className={`text-xs font-bold ${forecast?.color ?? "text-muted"}`}>
              {forecast ? `${forecast.text} · ${ai.confidence} confidence` : "—"}
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
