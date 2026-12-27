import { Button } from "../../components/ui/button";
import { Badge } from "../../components/ui/badge";
import { useOrders, useCancelOrder } from "../../api/queries";
import { fmtPrice } from "../../lib/formatters";

export default function OrderList() {
  const { data: orders = [], isLoading, error } = useOrders();
  const cancel = useCancelOrder();
  if (isLoading) return <div className="text-sm text-muted p-4">Loading orders...</div>;
  if (error) return <div className="text-sm text-down p-4">{error.message}</div>;
  if (orders.length === 0) return <div className="text-sm text-muted p-4">No orders yet.</div>;

  return (
    <div className="overflow-x-auto rounded-xl border border-surface-border bg-surface-card">
      <table className="w-full text-sm">
        <thead className="bg-surface-muted text-xs uppercase text-muted">
          <tr>
            <th className="px-4 py-2 text-left">Ticker</th>
            <th className="px-4 py-2 text-left">Side</th>
            <th className="px-4 py-2 text-right">Qty</th>
            <th className="px-4 py-2 text-right">Price</th>
            <th className="px-4 py-2 text-left">Status</th>
            <th className="px-4 py-2 text-right">Actions</th>
          </tr>
        </thead>
        <tbody>
          {orders.slice(0, 20).map((o) => (
            <tr key={o.id} className="border-t border-surface-border">
              <td className="px-4 py-2 font-semibold">{o.symbol}</td>
              <td className="px-4 py-2">
                <Badge variant={o.side === "buy" ? "success" : "destructive"}>{o.side}</Badge>
              </td>
              <td className="px-4 py-2 text-right font-mono">{o.quantity}</td>
              <td className="px-4 py-2 text-right font-mono">
                {o.fill_price ?? o.limit_price ? `$${fmtPrice(o.fill_price ?? o.limit_price)}` : "—"}
              </td>
              <td className="px-4 py-2">
                <Badge variant="outline" title={o.reject_reason}>{o.status}</Badge>
              </td>
              <td className="px-4 py-2 text-right">
                {["pending", "partially_filled"].includes(o.status) && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => cancel.mutate(o.id)}
                  >
                    Cancel
                  </Button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
