import { useEffect, useRef, useState } from "react";
import { createChart } from "lightweight-charts";
import { startOf } from "@/lib/ranges";
import { PerformancePills } from "./PerformancePills";

// Hex colors for Lightweight Charts canvas — CSS vars not supported in canvas context
const CHART_COLORS = {
  bg: "transparent",
  text: "#71717a",
  grid: "#e5e7eb",
  border: "#d4d4d8",
  up: "#059669",
  down: "#e11d48",
};

/** `candles`: daily bars, oldest first. */
export function ChartSection({ candles = [], isLoading = false }) {
  const containerRef = useRef(null);
  const [range, setRange] = useState("6M");

  useEffect(() => {
    if (!containerRef.current || candles.length === 0) return;

    const chart = createChart(containerRef.current, {
      width: containerRef.current.clientWidth,
      height: 380,
      layout: {
        background: { color: CHART_COLORS.bg },
        textColor: CHART_COLORS.text,
        fontFamily: "Geist, system-ui, sans-serif",
      },
      grid: {
        vertLines: { color: CHART_COLORS.grid },
        horzLines: { color: CHART_COLORS.grid },
      },
      rightPriceScale: { borderColor: CHART_COLORS.border },
      timeScale: { borderColor: CHART_COLORS.border },
    });

    const series = chart.addCandlestickSeries({
      upColor: CHART_COLORS.up,
      downColor: CHART_COLORS.down,
      borderVisible: false,
      wickUpColor: CHART_COLORS.up,
      wickDownColor: CHART_COLORS.down,
    });

    const start = startOf(range, candles.at(-1).date);
    series.setData(
      candles.filter((c) => c.date >= start).map((c) => ({
        time: c.date,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );
    chart.timeScale().fitContent();

    const handleResize = () => {
      if (containerRef.current) {
        chart.applyOptions({ width: containerRef.current.clientWidth });
      }
    };
    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
    };
  }, [candles, range]);

  return (
    <div id="chart" className="bg-surface border border-surface-border rounded-md p-3 mb-4">
      <h3 className="text-sm font-bold text-foreground mb-2">Chart</h3>
      {isLoading ? (
        <div className="h-[380px] bg-surface-muted rounded animate-pulse" />
      ) : candles.length === 0 ? (
        <div className="h-24 flex items-center justify-center text-xs text-muted">No prices for this ticker</div>
      ) : (
        <div ref={containerRef} className="w-full h-[380px]" />
      )}
      <PerformancePills candles={candles} activeRange={range} onChange={setRange} />
    </div>
  );
}
