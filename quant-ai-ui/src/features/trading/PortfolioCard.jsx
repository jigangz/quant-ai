import { Card, CardContent, CardHeader, CardTitle } from "../../components/ui/card";
import { usePortfolio, useResetPortfolio } from "../../api/queries";
import { LoadingOverlay } from "../../components/LoadingSpinner";
import ErrorState from "../../components/ErrorState";
import ConfirmDialog from "../../components/ConfirmDialog";
import { Button } from "../../components/ui/button";
import { fmtPrice, fmtPct, classForDelta } from "../../lib/formatters";
import { RefreshCw } from "lucide-react";

export default function PortfolioCard() {
  const { data, isLoading, error, refetch } = usePortfolio();
  const reset = useResetPortfolio();

  if (isLoading) return <LoadingOverlay label="Loading portfolio..." />;
  if (error) return <ErrorState error={error} onRetry={refetch} />;

  // the API's percentages are already in percent, fmtPct wants a fraction
  const { cash, total_equity: equity, total_unrealized_pnl: pnl = 0, total_unrealized_pnl_pct: pnlPct = 0 } = data ?? {};
  const positions = data?.positions ?? [];

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between pb-3">
        <CardTitle>Portfolio</CardTitle>
        <ConfirmDialog
          trigger={<Button size="sm" variant="outline"><RefreshCw className="h-3 w-3" /> Reset</Button>}
          title="Reset portfolio?"
          description="All positions and trade history will be cleared. This cannot be undone."
          confirmLabel="Reset"
          destructive
          onConfirm={() => reset.mutate()}
        />
      </CardHeader>
      {reset.error && <p className="px-6 pb-3 text-sm text-down">{reset.error.message}</p>}
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-3">
          <div>
            <p className="text-xs text-muted uppercase">Cash</p>
            <p className="text-lg font-mono font-semibold">${fmtPrice(cash)}</p>
          </div>
          <div>
            <p className="text-xs text-muted uppercase">Equity</p>
            <p className="text-lg font-mono font-semibold">${fmtPrice(equity)}</p>
          </div>
          <div>
            <p className="text-xs text-muted uppercase">Unrealized P&L</p>
            <p className={`text-lg font-mono font-semibold ${classForDelta(pnl)}`}>
              {pnl >= 0 ? "+" : "-"}${fmtPrice(Math.abs(pnl))} ({fmtPct(pnlPct / 100)})
            </p>
          </div>
          <div>
            <p className="text-xs text-muted uppercase">Positions</p>
            <p className="text-lg font-mono font-semibold">{positions.length}</p>
          </div>
        </div>
        {positions.length > 0 && (
          <div className="border-t border-surface-border pt-3 space-y-1">
            {positions.map((p) => (
              <div key={p.symbol} className="flex justify-between text-sm">
                <span className="font-semibold">{p.symbol}</span>
                <span className="text-muted">{p.quantity} @ ${fmtPrice(p.avg_cost)}</span>
                <span className={`font-mono ${classForDelta(p.unrealized_pnl)}`}>{fmtPct(p.unrealized_pnl_pct / 100)}</span>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
