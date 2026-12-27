import { BASE, decide, fallBack, useServer } from "./server";
import { recorded } from "./snapshot";

const SLOW_MS = 8_000; // the free server has a tenth of a CPU, and the recording is at hand
const NOT_RECORDED = {
  asleep: "The live server is asleep right now (free tier), and this is not part of the recorded demo. It is being woken up in the background, so try again in a minute.",
  behind: "This is not part of the recorded demo, and the prices on the live server are older than the recording.",
  slow: "This is not part of the recorded demo. Reload the page to ask the live server.",
};

/** What a failed call says: FastAPI puts a string, an object or a list of field errors into `detail`, the rate limiter
 * a `message` next to it. */
function reasonOf(text) {
  try {
    const { detail, message } = JSON.parse(text);
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ");
    return detail?.message || detail?.error || String(detail ?? message);
  } catch {
    return text;
  }
}

async function live(path, options) {
  const res = await fetch(`${BASE}${path}`, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) {
    throw Object.assign(new Error(`API error ${res.status}: ${reasonOf(await res.text())}`), { status: res.status });
  }
  return res.json();
}

/**
 * Ask the API; while it is asleep, answer from the recording.
 * An API that fails, takes longer than SLOW_MS or had too many requests switches the site to the recording, if the
 * recording has the answer.
 */
async function request(path, options = {}) {
  const [method, body] = [options.method ?? "GET", options.body && JSON.parse(options.body)];
  await decide();
  const { mode, why } = useServer.getState();
  if (mode === "recorded") {
    const answer = await recorded(method, path, body);
    if (answer === undefined) throw new Error(NOT_RECORDED[why]);
    return answer;
  }

  const answer = live(path, options);
  let timer;
  const slow = new Promise((resolve) => (timer = setTimeout(resolve, SLOW_MS, "slow")));
  try {
    const first = await Promise.race([answer, slow]);
    if (first !== "slow") return first;
  } catch (error) {
    if (error.status < 500 && error.status !== 429) throw error; // an answer, only not the one hoped for
  } finally {
    clearTimeout(timer);
  }
  const known = await recorded(method, path, body);
  if (known === undefined) return answer;
  answer.catch(() => {});
  fallBack();
  return known;
}

// ===================================
// Market Data
// ===================================
/** Daily bars, newest first. */
export function getMarket(ticker, limit = 30) {
  return request(`/data/market?ticker=${encodeURIComponent(ticker)}&limit=${limit}`);
}

// ===================================
// Prediction
// ===================================
export function predict(payload) {
  return request(`/predict`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// V4 Pivot · Phase 2 · Volatility Prediction
export function predictVolatility({ ticker, model_id = null, horizon_days = 5 }) {
  return request(`/predict/volatility`, {
    method: "POST",
    body: JSON.stringify({ ticker, model_id, horizon_days }),
  });
}

// V5 Phase D · Cross-sectional Top-N strength ranking
export function getRanking(topN = 20) {
  return request(`/predict/ranking?top_n=${encodeURIComponent(topN)}`);
}

// V5 Phase E · Out-of-sample Top-N portfolio backtest
export function getRankingBacktest({ topPct = 0.1, costBps = 10, longShort = false } = {}) {
  return request(
    `/backtest/ranking?top_pct=${topPct}&cost_bps=${costBps}&long_short=${longShort}`
  );
}

// ===================================
// SHAP Explain
// ===================================
export function explain(ticker) {
  return request(`/explain?ticker=${ticker}`);
}

// ===================================
// Search
// ===================================
export function search(q) {
  return request(`/search?q=${encodeURIComponent(q)}`);
}

// ===================================
// Training
// ===================================
export function train(payload) {
  return request(`/train`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getRunStatus(runId) {
  return request(`/runs/${runId}`);
}

export function listRuns(limit = 20) {
  return request(`/runs?limit=${limit}`);
}

// ===================================
// Models
// ===================================
export function listModels(status = "active", limit = 50) {
  return request(`/models?status=${status}&limit=${limit}`);
}

export function getModel(modelId) {
  return request(`/models/${modelId}`);
}

export function promoteModel(modelId) {
  return request(`/models/${modelId}/promote`, {
    method: "POST",
  });
}

export function demoteModel() {
  return request(`/models/promoted`, {
    method: "DELETE",
  });
}

export function getPromotedModel() {
  return request(`/models/promoted`);
}

export function listModelTypes() {
  return request(`/models/types`);
}

// ===================================
// Features
// ===================================
export function listFeatureGroups() {
  return request(`/features/groups`);
}

// ===================================
// Strategies
// ===================================
export function listStrategies() {
  return request(`/api/strategies`);
}

export function getStrategy(name) {
  return request(`/api/strategies/${name}`);
}

export function generateSignals(name, payload) {
  return request(`/api/strategies/${name}/signals`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runStrategyBacktest(name, payload) {
  return request(`/api/strategies/${name}/backtest`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// ===================================
// Paper Trading
// ===================================
export function placeOrder(payload) {
  return request(`/api/trading/orders`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listOrders(limit = 50) {
  return request(`/api/trading/orders?limit=${limit}`);
}

export function cancelOrder(orderId) {
  return request(`/api/trading/orders/${orderId}`, { method: "DELETE" });
}

export function getPortfolio() {
  return request(`/api/trading/portfolio`);
}

export function resetPortfolio() {
  return request(`/api/trading/portfolio/reset`, { method: "POST" });
}

export function getTrades(limit = 50) {
  return request(`/api/trading/trades?limit=${limit}`);
}

// === Optimization ===

export function optimizeModel(payload) {
  return post("/api/optimize/model", payload);
}

export function optimizeStrategy(payload) {
  return post("/api/optimize/strategy", payload);
}

// ===================================
// Dashboard V2 — Agents + RAG
// ===================================
function post(path, body) {
  return request(path, { method: "POST", body: JSON.stringify(body) });
}

export function agentTechnical({ ticker, model_id = null, include_shap = true, top_features = 5 }) {
  return post("/agents/technical", { ticker, model_id, include_shap, top_features });
}

export function agentSummary({ tickers, model_id = null }) {
  return post("/agents/summary", { tickers, model_id });
}

export function ragAnswer({ query, top_k = 5 }) {
  return post("/rag/answer", { query, top_k });
}

// G3 is now implemented backend-side (V4 P2). Pass ticker + optional label_type
// as query params; backend filters. Falls back to client-side filter if the
// backend is still on pre-V4 schema.
export function getModelsForTicker(
  ticker,
  { status = "active", labelType = null } = {},
) {
  const params = new URLSearchParams({ status, limit: "50", ticker });
  if (labelType) params.set("label_type", labelType);
  return request(`/models?${params.toString()}`).then((res) => {
    const models = Array.isArray(res) ? res : (res.models ?? []);
    // Defensive: pre-V4 backends ignore `ticker`, so filter locally too.
    return models.filter((m) => (m.tickers ?? []).includes(ticker));
  });
}

// G2 (docs/backend-gaps.md): no /tickers/{ticker}/related endpoint.
// MVP: static sector-peer map until backend exposes a sector API.
const SECTOR_PEERS = {
  AAPL: ["MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"],
  MSFT: ["AAPL", "GOOGL", "AMZN", "NVDA", "META", "CRM"],
  GOOGL: ["AAPL", "MSFT", "AMZN", "META", "NVDA", "NFLX"],
  AMZN: ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "WMT"],
  NVDA: ["AAPL", "MSFT", "AMD", "GOOGL", "META", "TSM"],
  TSLA: ["F", "GM", "RIVN", "NIO", "LCID", "XPEV"],
  META: ["GOOGL", "AAPL", "AMZN", "SNAP", "PINS", "NFLX"],
  JPM: ["BAC", "WFC", "C", "GS", "MS", "USB"],
  V: ["MA", "AXP", "PYPL", "XYZ", "COF", "FIS"],
  WMT: ["TGT", "COST", "AMZN", "KR", "HD", "LOW"],
};

export function getRelatedStocks(ticker, { limit = 6 } = {}) {
  const peers = SECTOR_PEERS[ticker] ?? [];
  return Promise.resolve(peers.slice(0, limit));
}

// G1 (docs/backend-gaps.md): no /models/{id}/accuracy endpoint yet.
// MVP: return null placeholder; UI shows "数据积累中".
export function getSeasonalAccuracy() {
  return Promise.resolve({ monthly: null, overall: null });
}

export function getSentiment({ ticker, days = 30 }) {
  return request(`/data/sentiment?ticker=${encodeURIComponent(ticker)}&days=${days}`);
}

// ===================================
// V4 Phase 4 — Meta-Labeling (P4)
// ===================================

/** GET /models?label_type=meta_label&ticker=X, with the names the signal console reads. */
export function getMetaLabelModels(ticker) {
  const qs = ticker ? `&ticker=${encodeURIComponent(ticker)}` : "";
  return request(`/models?label_type=meta_label${qs}`).then((body) =>
    (body.models ?? []).map((m) => ({ ...m, model_id: m.id }))
  );
}

/** GET /api/meta-label/coverage?strategy=X */
export function getMetaCoverage(strategyName) {
  return request(
    `/api/meta-label/coverage?strategy=${encodeURIComponent(strategyName)}`
  );
}

/** POST /api/signal-score */
export function postSignalScore(payload) {
  return request(`/api/signal-score`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** POST /api/meta-label/train */
export function postMetaLabelTrain(payload) {
  return request(`/api/meta-label/train`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}



// ===================================
// V4 P5 — Leaderboard / Accuracy / Ablation
// ===================================

/** GET /models?label_type=&status=&ticker= */
export function getModels({ label_type, status = "active", ticker } = {}) {
  const qs = new URLSearchParams();
  if (label_type) qs.set("label_type", label_type);
  if (status) qs.set("status", status);
  if (ticker) qs.set("ticker", ticker);
  return request(`/models?${qs}`).then((body) => body.models || body || []);
}

/** GET /models/{id}/accuracy?window_days=&resolve= */
export function getModelAccuracy(modelId, { window_days = 30, resolve = true } = {}) {
  const qs = new URLSearchParams({ window_days, resolve });
  return request(`/models/${encodeURIComponent(modelId)}/accuracy?${qs}`);
}

/** POST /api/ablation/run */
export function postAblationRun(payload) {
  return request(`/api/ablation/run`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
