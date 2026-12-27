import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import TickerPicker from "@/features/signal-console/TickerPicker";
import StrategyMatrix from "@/features/signal-console/StrategyMatrix";
import SignalDetail from "@/features/signal-console/SignalDetail";
import { useMetaLabelTrain } from "@/api/signalQueries";
import { META_STRATEGIES } from "@/lib/metrics";

export default function SignalConsolePage() {
  const [params] = useSearchParams();
  const only = META_STRATEGIES.find((s) => s === params.get("strategy"));
  const [selectedTickers, setSelectedTickers] = useState(["AAPL", "MSFT", "GOOGL"]);
  const [selection, setSelection] = useState(null);
  const train = useMetaLabelTrain();
  const qc = useQueryClient();

  const onTrain = ({ ticker, strategy }) => {
    train.mutate(
      {
        ticker,
        primary: { source: "strategy", strategy_name: strategy },
        barrier: { tp_k: 2.0, sl_k: 1.0, timeout_days: 5, vol_source: "realized_sigma" },
        cv: { n_splits: 5, embargo_pct: 0.01 },
        model: { type: "xgboost" },
        window: { lookback_days: 730, feature_group: "ta_basic" },
      },
      {
        onSuccess: (data) => {
          setSelection({ ticker, strategy, model_id: data.model_id });
          qc.invalidateQueries({ queryKey: ["meta-label-models", ticker] });
        },
      },
    );
  };

  return (
    <div className="space-y-4">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold">Signal Console</h1>
        <p className="text-sm text-muted">
          How far can a strategy&apos;s signals be trusted? A second model learned, per stock and strategy, which signals
          reached their target. Click a cell to score the latest one.
          {only && (
            <Link to="/signal-console" className="ml-2 text-accent hover:underline">Showing {only} only, show all</Link>
          )}
        </p>
      </header>

      <TickerPicker selected={selectedTickers} onChange={setSelectedTickers} />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2">
          <StrategyMatrix
            tickers={selectedTickers}
            strategies={only ? [only] : META_STRATEGIES}
            onSelect={setSelection}
            onTrain={onTrain}
          />
          {train.isPending && (
            <div className="mt-2 text-xs text-warn">Training meta-model... (may take ~5s)</div>
          )}
          {train.isError && (
            <div className="mt-2 text-xs text-down">
              Train failed: {String(train.error?.message || "unknown")}
            </div>
          )}
        </div>
        <div>
          <SignalDetail selection={selection} />
        </div>
      </div>
    </div>
  );
}
