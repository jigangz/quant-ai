import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, it, expect, vi } from "vitest";

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual("@/api/client");
  return {
    ...actual,
    // newest first, as the API sends it
    getMarket: vi.fn(async () => [
      { date: "2026-04-17", open: 268, high: 272, low: 267, close: 270.23, volume: 48e6 },
      { date: "2026-04-16", open: 260, high: 265, low: 258, close: 263, volume: 45e6 },
    ]),
    agentTechnical: vi.fn(async () => ({
      prediction: "up",
      probability: 0.68,
      confidence: "high",
      summary: "主因 RSI 超卖反弹 + MA 金叉。",
      top_features: [{ name: "RSI 14", contribution: 0.28 }],
      signals: [{ indicator: "RSI", signal: "bullish", strength: "strong" }],
      model_id: "xgb-42",
      model_horizon_days: 5,
    })),
    agentSummary: vi.fn(async () => ({ analyses: [{ ticker: "MSFT", signal: "bearish" }] })),
    getModel: vi.fn(async () => ({
      id: "xgb-42",
      model_type: "xgboost",
      label_type: "direction",
      tickers: ["AAPL", "MSFT"],
      n_features: 12,
      feature_groups: ["ta_basic"],
      metrics: { test_auc: 0.527 },
      created_at: "2026-04-01T00:00:00",
    })),
    getModelsForTicker: vi.fn(async () => []),
    getRelatedStocks: vi.fn(async () => ["MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]),
    getSeasonalAccuracy: vi.fn(async () => ({ monthly: null, overall: null })),
    getSentiment: vi.fn(async () => ({ news: [] })),
    ragAnswer: vi.fn(),
  };
});

import DashboardPage from "@/pages/DashboardPage";

const renderPage = (url = "/dashboard?ticker=AAPL") => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[url]}>
        <DashboardPage />
      </MemoryRouter>
    </QueryClientProvider>
  );
};

describe("DashboardPage", () => {
  it("renders its sections, and leaves out the ones without data", async () => {
    renderPage();
    // Wait for AI data to load (appears after agentTechnical query resolves)
    await waitFor(() => expect(screen.getAllByText(/AI Prediction/).length).toBeGreaterThan(0), { timeout: 5000 });
    expect(screen.getAllByText(/Why this call/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/SHAP Top 3/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Chart/).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Key Stats").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Related Stocks").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Models trained on AAPL/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Technicals/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/News|Seasonality/)).not.toBeInTheDocument();
    expect(screen.getAllByText(/Paper trade on this signal/).length).toBeGreaterThan(0);
  });

  it("shows the newest close, the change since the day before, and where the forecast comes from", async () => {
    renderPage();
    expect(await screen.findByText("+7.23 (+2.75%)")).toBeInTheDocument();
    expect(screen.getAllByText("270.23").length).toBeGreaterThan(0);
    expect(await screen.findByText(/xgboost model trained on daily data of AAPL, MSFT/)).toHaveTextContent("Test AUC 0.527");
    expect(await screen.findByText(/🤖 Bearish/)).toBeInTheDocument();
  });

  it("wraps content in ThemeScope light", async () => {
    const { container } = renderPage();
    await waitFor(() => expect(screen.getAllByText("AAPL").length).toBeGreaterThan(0));
    expect(container.querySelector("[data-theme='light']")).not.toBeNull();
  });
});
