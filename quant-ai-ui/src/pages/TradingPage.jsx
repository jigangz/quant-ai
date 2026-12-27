import { useState } from "react";
import PageHeader from "../components/PageHeader";
import { Card, CardHeader, CardTitle, CardContent } from "../components/ui/card";
import OrderForm from "../features/trading/OrderForm";
import PortfolioCard from "../features/trading/PortfolioCard";
import OrderList from "../features/trading/OrderList";
import TradeHistory from "../features/trading/TradeHistory";
import { useLivePrices } from "../features/trading/useLivePrices";
import { useLiveStore } from "../stores/liveStore";
import { Badge } from "../components/ui/badge";
import { fmtPrice } from "../lib/formatters";
import { loadWatchlist } from "../lib/watchlist";

export default function TradingPage() {
  const [symbols] = useState(loadWatchlist);
  useLivePrices(symbols);
  const connected = useLiveStore((s) => s.connectionStatus) === "connected";
  const prices = useLiveStore((s) => s.prices);

  return (
    <div>
      <PageHeader
        title="Paper Trading"
        subtitle="Market orders fill at the last daily close. No real money, one shared demo account."
        actions={<Badge variant={connected ? "success" : "warning"}>Price stream {connected ? "on" : "off"}</Badge>}
      />
      {connected && (
        <div className="flex flex-wrap items-baseline gap-x-6 gap-y-1 mb-6 text-sm">
          {symbols.map((s) => (
            <span key={s}>
              <span className="font-medium text-foreground">{s}</span>{" "}
              <span className="font-mono text-muted">{fmtPrice(prices[s]?.price)}</span>
            </span>
          ))}
          <span className="text-xs text-muted">simulated ticks around the last close</span>
        </div>
      )}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <PortfolioCard />
          <Card>
            <CardHeader><CardTitle>Orders</CardTitle></CardHeader>
            <CardContent><OrderList /></CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Recent Trades</CardTitle></CardHeader>
            <CardContent><TradeHistory /></CardContent>
          </Card>
        </div>
        <div>
          <Card>
            <CardHeader><CardTitle>Place Order</CardTitle></CardHeader>
            <CardContent><OrderForm /></CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
