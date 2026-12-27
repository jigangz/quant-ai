import { RANGES, changeOver } from "@/lib/ranges";

/** `candles`: daily bars, oldest first. */
export function PerformancePills({ candles = [], activeRange = "6M", onChange = () => {} }) {
  return (
    <div className="grid grid-cols-6 gap-0.5 text-[10px] text-center mt-1">
      {RANGES.map(([label]) => {
        const change = changeOver(label, candles);
        const color = change == null ? "text-muted" : change >= 0 ? "text-up" : "text-down";
        return (
          <button
            key={label}
            onClick={() => onChange(label)}
            className={`py-1.5 rounded transition-colors ${label === activeRange ? "bg-surface-muted" : "hover:bg-surface-muted/50"}`}
          >
            <div className="text-muted">{label}</div>
            <div className={color}>{change == null ? "—" : `${change >= 0 ? "+" : ""}${change.toFixed(2)}%`}</div>
          </button>
        );
      })}
    </div>
  );
}
