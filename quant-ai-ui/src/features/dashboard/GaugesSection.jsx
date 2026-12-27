import { Gauge } from "./Gauge";

const OSCILLATORS = /^(RSI|MACD|STOCH)/;
const AVERAGES = /^[SE]?MA(_|$)/;

const DIR_VAL = { bullish: 1, bearish: -1, neutral: 0, up: 1, down: -1 };
const STR_VAL = { strong: 1.0, moderate: 0.67, weak: 0.33, "": 0.5 };

function aggregateSignals(signals, names) {
  const matched = signals.filter((s) => names.test((s.indicator ?? "").toUpperCase()));
  if (matched.length === 0) return 0;
  const sum = matched.reduce((acc, s) => {
    const dv = DIR_VAL[s.signal ?? s.direction] ?? 0;
    const sv = STR_VAL[(s.strength ?? "").toLowerCase()] ?? 0.5;
    return acc + dv * sv;
  }, 0);
  const avg = sum / matched.length;
  return Math.max(-2, Math.min(2, avg * 2));
}

function scoreToLabel(score) {
  if (score >= 1.5) return "Strong Buy";
  if (score >= 0.5) return "Buy";
  if (score <= -1.5) return "Strong Sell";
  if (score <= -0.5) return "Sell";
  return "Neutral";
}

/** `p` is P(up). */
function aiScore(p, confidence) {
  if (p == null) return 0;
  let base;
  if (p < 0.3) base = -2;
  else if (p < 0.45) base = -1;
  else if (p <= 0.55) base = 0;
  else if (p <= 0.7) base = 1;
  else base = 2;
  const mult = confidence === "high" ? 1.0 : confidence === "medium" ? 0.7 : 0.4;
  return Math.max(-2, Math.min(2, base * mult));
}

export function GaugesSection({ probability, confidence, signals = [] }) {
  const oscScore = aggregateSignals(signals, OSCILLATORS);
  const maScore = aggregateSignals(signals, AVERAGES);
  const ai = aiScore(probability, confidence);

  return (
    <section id="technicals" className="mb-4">
      <h3 className="text-sm font-bold text-foreground">Technicals</h3>
      <p className="text-[10px] text-muted mb-2">
        {signals.length ? signals.map((s) => s.description).join(" · ") : "The model in use has no RSI, MACD or moving averages"}
      </p>
      <div className="grid grid-cols-3 gap-4">
        <Gauge label="Oscillators" score={oscScore} scoreLabel={scoreToLabel(oscScore)} />
        <Gauge label="🤖 AI Model Summary" score={ai} scoreLabel={scoreToLabel(ai)} emphasized />
        <Gauge label="Moving Averages" score={maScore} scoreLabel={scoreToLabel(maScore)} />
      </div>
    </section>
  );
}
