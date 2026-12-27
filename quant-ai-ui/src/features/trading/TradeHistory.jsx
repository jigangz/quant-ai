import { useTrades } from "../../api/queries";
import { Badge } from "../../components/ui/badge";
import { fmtPrice, fmtDatetime } from "../../lib/formatters";

export default function TradeHistory() {
  const { data: trades = [], isLoading, error } = useTrades(20);
  if (isLoading) return <div className="text-sm text-muted p-4">Loading...</div>;
  if (error) return <div className="text-sm text-down p-4">{error.message}</div>;
  if (trades.length === 0) return <div className="text-sm text-muted p-4">No trades yet.</div>;

  return (
    <div className="overflow-x-auto rounded-xl border border-surface-border bg-surface-card">
      <table className="w-full text-sm">
        <thead className="bg-surface-muted text-xs uppercase text-muted">
          <tr>
            <th className="px-4 py-2 text-left">Time</th>
            <th className="px-4 py-2 text-left">Ticker</th>
            <th className="px-4 py-2 text-left">Side</th>
            <th className="px-4 py-2 text-right">Qty</th>
            <th className="px-4 py-2 text-right">Price</th>
          </tr>
        </thead>
        <tbody>
          {trades.map((t) => (
            <tr key={t.id} className="border-t border-surface-border">
              <td className="px-4 py-2 text-muted text-xs">{fmtDatetime(t.timestamp)}</td>
              <td className="px-4 py-2 font-semibold">{t.symbol}</td>
              <td className="px-4 py-2">
                <Badge variant={t.side === "buy" ? "success" : "destructive"}>{t.side}</Badge>
              </td>
              <td className="px-4 py-2 text-right font-mono">{t.quantity}</td>
              <td className="px-4 py-2 text-right font-mono">${fmtPrice(t.price)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
