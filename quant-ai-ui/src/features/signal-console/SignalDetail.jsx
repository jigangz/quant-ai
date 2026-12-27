import { useEffect } from "react";
import { useSignalScorePreview } from "@/api/signalQueries";
import { fmtDate, fmtSigned } from "@/lib/formatters";

const PANEL = "p-6 bg-surface-muted rounded-lg";
const ACTION_COLOR = { trade: "text-up", skip: "text-down" };

export default function SignalDetail({ selection }) {
  const { mutate, data: resp, error, isPending } = useSignalScorePreview();
  const { ticker, strategy, model_id } = selection ?? {};

  useEffect(() => {
    if (model_id) mutate({ ticker, meta_model_id: model_id, strategy_name: strategy });
  }, [ticker, strategy, model_id, mutate]);

  if (!selection) {
    return <div className={`${PANEL} text-sm text-muted`}>Select a cell in the matrix to see signal detail.</div>;
  }
  if (error) return <div className={`${PANEL} text-sm text-down`}>{error.message}</div>;
  if (isPending || !resp) {
    return (
      <div className={`${PANEL} text-sm text-muted`}>
        Loading signal score for {ticker} × {strategy}...
      </div>
    );
  }

  const heading = <div className="text-xs text-muted">{ticker} × {strategy}</div>;
  if (!resp.triggered) {
    return (
      <div className={`${PANEL} space-y-2`}>
        {heading}
        <div className="text-sm text-warn">
          The strategy is silent at the latest close: {resp.reason || "did not trigger"}
        </div>
      </div>
    );
  }

  const { recommended_action: action, sizing_hint: sizing, meta_model: model } = resp;
  return (
    <div className={`${PANEL} space-y-4`}>
      {heading}

      <div className="grid grid-cols-2 gap-3">
        <Metric label="Reliability score" value={resp.reliability_score?.toFixed(2) ?? "—"} />
        <Metric label="Expected R" value={fmtSigned(resp.expected_R, 2)} />
        <Metric label="Signal" value={resp.signal > 0 ? "Long (+1)" : "Short (-1)"} />
        <Metric label="CV AUC" value={model?.cv_auc?.toFixed(2) ?? "—"} />
      </div>

      <div className={`text-lg font-bold ${ACTION_COLOR[action] ?? "text-warn"}`}>
        Action: {action?.toUpperCase() ?? "—"}
      </div>

      {sizing?.half_kelly_fraction != null && (
        <div className="text-xs text-muted space-y-1">
          <div>Sizing hint (half-Kelly): {(sizing.half_kelly_fraction * 100).toFixed(1)}% of capital</div>
          <div>Raw Kelly: {(sizing.raw_kelly * 100).toFixed(1)}% · Cap: {(sizing.cap * 100).toFixed(0)}%</div>
        </div>
      )}

      <div className="text-[10px] text-muted pt-2 border-t border-surface-border break-words">
        {resp.signal_date && `Signal of ${fmtDate(resp.signal_date)} · `}Model {model?.id}
      </div>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="bg-surface rounded px-3 py-2">
      <div className="text-[10px] uppercase text-muted">{label}</div>
      <div className="text-lg font-semibold text-foreground">{value}</div>
    </div>
  );
}
