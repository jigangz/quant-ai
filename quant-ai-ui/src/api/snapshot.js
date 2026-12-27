/**
 * Answers the real API gave, recorded by scripts/build_demo_snapshot.py. The site uses them while the API is asleep.
 */
import { useServer } from "./server";

let loading = null;

function load() {
  loading ??= fetch("/snapshot.json")
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`recording: ${res.status}`))))
    .then((snapshot) => {
      useServer.setState({ asOf: snapshot.as_of });
      return snapshot;
    })
    .catch(() => {
      loading = null; // try again with the next request
      return null;
    });
  return loading;
}

const sorted = (value) =>
  value && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(Object.keys(value).sort().map((k) => [k, sorted(value[k])]))
    : Array.isArray(value)
      ? value.map(sorted)
      : value;

/** The same key as key_of() in scripts/build_demo_snapshot.py. */
export const keyOf = (method, path, body) =>
  `${method} ${path}${body == null ? "" : ` ${JSON.stringify(sorted(body))}`}`;

/** Requests the recording answers by cutting down one it holds; everything else needs an exact match. */
function derived(answers, method, path, body) {
  const [route, query] = path.split("?");
  const params = new URLSearchParams(query);

  if (route === "/predict/ranking") {
    const full = answers["GET /predict/ranking?top_n=100"];
    return full && { ...full, rankings: full.rankings.slice(0, Number(params.get("top_n"))) };
  }
  if (route === "/data/market") {
    return answers[`GET /data/market?ticker=${params.get("ticker")}&limit=260`]?.slice(0, Number(params.get("limit") ?? 30));
  }
  if (route === "/models") {
    const all = answers["GET /models?status=active&limit=50"];
    const [label, ticker] = [params.get("label_type"), params.get("ticker")];
    const models = (all?.models ?? []).filter(
      (m) => (!label || m.label_type === label) && (!ticker || m.tickers.includes(ticker))
    );
    return all && { ...all, models, total: models.length };
  }
  if (route === "/agents/summary" && method === "POST") return summaryOf(answers, body.tickers);
  return undefined;
}

/** The portfolio summary for any mix of recorded tickers, counted like portfolio_summary() in app/api/agents.py. */
function summaryOf(answers, tickers) {
  const all = answers["POST /agents/summary"]; // every recorded ticker
  const analyses = tickers.map((t) => all?.analyses.find((a) => a.ticker === t)).filter(Boolean);
  if (!analyses.length) return undefined;
  const [up, down] = ["bullish", "bearish"].map((s) => analyses.filter((a) => a.signal === s).length);
  const overall = up > down * 1.5 ? "bullish" : down > up * 1.5 ? "bearish" : "mixed";
  const top = [...analyses].sort((a, b) => Math.abs(b.probability - 0.5) - Math.abs(a.probability - 0.5))[0];
  const missing = tickers.filter((t) => !analyses.some((a) => a.ticker === t));
  return {
    ...all,
    analyses,
    overall_signal: overall,
    bullish_count: up,
    bearish_count: down,
    summary:
      `${up} bullish and ${down} bearish out of ${analyses.length}. ` +
      `Strongest signal: ${top.ticker} (${top.signal}, P(up) ${(top.probability * 100).toFixed(1)}%).` +
      (missing.length ? ` Not in the recording: ${missing.join(", ")}.` : ""),
  };
}

/** The recorded answer for a request, or undefined. */
export async function recorded(method, path, body) {
  const answers = (await load())?.responses;
  return answers && (answers[keyOf(method, path, body)] ?? derived(answers, method, path, body));
}
