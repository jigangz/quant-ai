import { fmtVolume } from "@/lib/formatters";

export function KeyDataGrid({ latestCandle, prevClose }) {
  const items = [
    { label: "Volume", value: fmtVolume(latestCandle?.volume) },
    { label: "Previous Close", value: prevClose?.toFixed(2) ?? "—" },
    { label: "Open", value: latestCandle?.open?.toFixed(2) ?? "—" },
    { label: "Day's Range", value: latestCandle ? `${latestCandle.low?.toFixed(2)} — ${latestCandle.high?.toFixed(2)}` : "—" },
  ];
  return (
    <div className="mb-4">
      <h3 className="text-sm font-bold text-foreground mb-2">Key Stats</h3>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {items.map((i) => (
          <div key={i.label}>
            <div className="text-[10px] text-muted">{i.label}</div>
            <div className="text-sm font-mono text-foreground">{i.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
