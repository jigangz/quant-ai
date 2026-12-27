import { useEffect } from "react";
import { BASE, useServer } from "../../api/server";
import { useLiveStore } from "../../stores/liveStore";

const WS_URL = `${BASE.replace(/^http/, "ws")}/api/trading/ws/prices`;

/** While the live server is up: simulated ticks around the last daily close of these symbols, into the live store. */
export function useLivePrices(symbols) {
  const live = useServer((s) => s.mode === "live");
  const { updatePrice, setConnectionStatus } = useLiveStore();
  const wanted = symbols.join(",");

  useEffect(() => {
    if (!live) return;
    let mounted = true;
    let ws, retry;

    const connect = (wait) => {
      setConnectionStatus("connecting");
      ws = new WebSocket(WS_URL);
      ws.onopen = () => {
        wait = 1000;
        setConnectionStatus("connected");
        ws.send(JSON.stringify({ action: "subscribe", symbols: wanted.split(",") }));
      };
      ws.onmessage = ({ data }) => {
        const msg = JSON.parse(data);
        if (msg.type !== "price_update") return;
        Object.values(msg.data).forEach((u) => updatePrice(u.symbol, u.price, u.timestamp));
      };
      ws.onclose = () => {
        if (!mounted) return;
        setConnectionStatus("disconnected");
        retry = setTimeout(connect, wait, Math.min(wait * 2, 30_000));
      };
    };
    connect(1000);

    return () => {
      mounted = false;
      clearTimeout(retry);
      ws.close();
      setConnectionStatus("disconnected");
    };
  }, [live, wanted, updatePrice, setConnectionStatus]);
}
