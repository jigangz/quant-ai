import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const DAY = { AAPL: [{ date: "2026-12-24", close: 3 }, { date: "2026-12-23", close: 2 }, { date: "2026-12-22", close: 1 }] };
const SNAPSHOT = {
  as_of: "2026-12-24",
  responses: {
    "GET /data/market?ticker=AAPL&limit=260": DAY.AAPL,
    "GET /predict/ranking?top_n=100": { success: true, rankings: [{ rank: 1 }, { rank: 2 }, { rank: 3 }] },
    "GET /models?status=active&limit=50": {
      total: 2,
      models: [
        { id: "d", label_type: "direction", tickers: ["AAPL"] },
        { id: "v", label_type: "volatility", tickers: ["MSFT"] },
      ],
    },
    "POST /agents/summary": {
      success: true,
      analyses: [
        { ticker: "AAPL", signal: "bearish", probability: 0.2 },
        { ticker: "MSFT", signal: "bearish", probability: 0.4 },
        { ticker: "NVDA", signal: "bullish", probability: 0.6 },
      ],
    },
    'POST /api/signal-score {"meta_model_id":"m","ticker":"AAPL"}': { reliability_score: 0.5 },
  },
};

const json = (body, status = 200) => ({
  ok: status < 400, status, json: async () => body, text: async () => JSON.stringify(body),
});
const never = () => new Promise(() => {});
const READY = json({ status: "ready", prices_until: "2999-01-02" });

/** The API client with a fresh memory; `api(path)` answers for the API, the recording is always there. */
async function site(api) {
  vi.resetModules();
  vi.stubGlobal("fetch", vi.fn(async (url) =>
    url === "/snapshot.json" ? json(SNAPSHOT) : api(url.replace(/^https?:\/\/[^/]+/, ""))));
  const [client, { useServer }] = await Promise.all([import("@/api/client"), import("@/api/server")]);
  return { ...client, mode: () => useServer.getState().mode, asOf: () => useServer.getState().asOf };
}
const asleep = () => Promise.reject(new TypeError("Failed to fetch"));

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe("while the API answers", () => {
  it("shows what it says, and why it refuses", async () => {
    const s = await site(async (path) =>
      path === "/health/ready" ? READY : path.includes("ZZZ") ? json({ detail: "no such ticker" }, 404) : json(["live"]));
    expect(await s.getMarket("AAPL")).toEqual(["live"]);
    await expect(s.getMarket("ZZZ")).rejects.toThrow("API error 404: no such ticker");
    expect(s.mode()).toBe("live");
  });

  it("reads the field errors of FastAPI", async () => {
    const s = await site(async (path) =>
      path === "/health/ready" ? READY : json({ detail: [{ loc: ["body", "quantity"], msg: "must be positive" }] }, 422));
    await expect(s.placeOrder({})).rejects.toThrow("API error 422: quantity: must be positive");
  });

  it.each([502, 429])("falls back to the recording when it breaks, and for the whole site (%s)", async (status) => {
    let up = true;
    const s = await site(async (path) => (path === "/health/ready" ? READY : up ? json(["live"]) : json({}, status)));
    expect(await s.getMarket("AAPL")).toEqual(["live"]);
    up = false;
    expect(await s.getMarket("AAPL")).toEqual(DAY.AAPL);
    up = true;
    expect(await s.getMarket("AAPL")).toEqual(DAY.AAPL);
    expect(s.mode()).toBe("recorded");
    await expect(s.getMarket("ZZZ")).rejects.toThrow(/Reload the page/);
  });

  it("says how long to wait when it had too many questions", async () => {
    const refusal = { error: "Too many requests", message: "Rate limit exceeded. Try again in 12s", retry_after: 12 };
    const s = await site(async (path) => (path === "/health/ready" ? READY : json(refusal, 429)));
    await expect(s.train({})).rejects.toThrow("Try again in 12s");
  });

  it("does not wait forever, but keeps waiting for what the recording does not hold", async () => {
    const s = await site(async (path) => (path === "/health/ready" ? READY : never()));
    const [known, unknown] = [s.getMarket("AAPL"), s.train({})];
    const settled = vi.fn();
    unknown.finally(settled);
    await vi.advanceTimersByTimeAsync(26_000);
    expect(await known).toEqual(DAY.AAPL);
    expect(settled).not.toHaveBeenCalled();
  });
});

describe("while the API has old prices", () => {
  const until = (day) => async (path) => json(path === "/health/ready" ? { status: "ready", prices_until: day } : ["live"]);

  it.each(["2020-01-02", null])("shows the recording as long as that is the newer one (%s)", async (day) => {
    const s = await site(until(day));
    const answer = s.getMarket("AAPL");
    await vi.advanceTimersByTimeAsync(2600);
    expect(await answer).toEqual(DAY.AAPL);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(s.mode()).toBe("recorded");
    await expect(s.getMarket("ZZZ")).rejects.toThrow(/older than the recording/);
  });

  it("shows live prices of the same day or newer", async () => {
    const s = await site(until("2999-01-02"));
    expect(await s.getMarket("AAPL")).toEqual(["live"]);
    expect(s.mode()).toBe("live");
  });
});

describe("while the API is asleep", () => {
  it("answers from the recording after a short wait and turns live when the server is up", async () => {
    let wakeUp;
    const s = await site((path) =>
      path === "/health/ready" ? new Promise((resolve) => (wakeUp = () => resolve(READY))) : Promise.resolve(json(["live"])));
    const answer = s.getMarket("AAPL");
    await vi.advanceTimersByTimeAsync(2600);
    expect(await answer).toEqual(DAY.AAPL);
    expect([s.mode(), s.asOf()]).toEqual(["recorded", "2026-12-24"]);

    wakeUp();
    await vi.advanceTimersByTimeAsync(0);
    expect(s.mode()).toBe("live");
    expect(await s.getMarket("AAPL")).toEqual(["live"]);
  });

  it("says so when the recording has no answer", async () => {
    const s = await site(asleep);
    await expect(s.train({ tickers: ["AAPL"] })).rejects.toThrow(/live server is asleep/);
    await expect(s.getMarket("ZZZ")).rejects.toThrow(/live server is asleep/);
  });

  it("cuts smaller answers out of the recorded ones", async () => {
    const s = await site(asleep);
    expect(await s.getMarket("AAPL", 2)).toEqual(DAY.AAPL.slice(0, 2));
    expect((await s.getRanking(2)).rankings).toHaveLength(2);
    expect((await s.getModels({ label_type: "volatility" })).map((m) => m.id)).toEqual(["v"]);
    expect((await s.getModelsForTicker("AAPL")).map((m) => m.id)).toEqual(["d"]);
  });

  it("finds a recorded body whatever the order of its keys", async () => {
    const s = await site(asleep);
    expect(await s.postSignalScore({ ticker: "AAPL", meta_model_id: "m" })).toEqual({ reliability_score: 0.5 });
  });

  it("sums up any mix of recorded tickers", async () => {
    const s = await site(asleep);
    const { summary, ...counts } = await s.agentSummary({ tickers: ["AAPL", "MSFT", "NVDA", "ZZZ"] });
    expect(counts).toMatchObject({ overall_signal: "bearish", bullish_count: 1, bearish_count: 2 });
    expect(summary).toBe(
      "1 bullish and 2 bearish out of 3. Strongest signal: AAPL (bearish, P(up) 20.0%). Not in the recording: ZZZ.");
  });
});
