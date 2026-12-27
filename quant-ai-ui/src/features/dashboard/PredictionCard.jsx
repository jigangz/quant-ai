import { directionOf } from "@/lib/direction";

const LOOK = {
  up: { label: "↗ Bullish", text: "text-up", chip: "bg-up/10 text-up" },
  down: { label: "↘ Bearish", text: "text-down", chip: "bg-down/10 text-down" },
};
const NEUTRAL = { label: "→ Neutral", text: "text-muted", chip: "bg-muted/10 text-muted" };

/** `probability` is P(up). */
export function PredictionCard({ prediction, probability, confidence = "low", horizon }) {
  const look = LOOK[directionOf(prediction)] ?? NEUTRAL;

  return (
    <div className="bg-surface border border-surface-border rounded-md p-3">
      <div className="text-[9px] uppercase tracking-wide text-muted">🤖 AI Prediction</div>
      <div className={`text-xl font-bold my-1 ${look.text}`}>{look.label}</div>
      <div className="flex gap-1 items-center text-[10px]">
        <span className={`px-1.5 py-0.5 rounded capitalize ${look.chip}`}>{confidence} confidence</span>
        <span className="px-1.5 py-0.5 bg-surface-muted rounded text-muted">{horizon ?? 5}d</span>
      </div>
      <div className="font-mono text-xs mt-2 text-foreground">P(up) {probability?.toFixed(2) ?? "—"}</div>
    </div>
  );
}
