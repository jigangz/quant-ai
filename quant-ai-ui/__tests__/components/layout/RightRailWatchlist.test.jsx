import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, it, expect, beforeEach, vi } from "vitest";
import { RightRailWatchlist } from "@/components/layout/RightRailWatchlist";

vi.mock("@/api/client", () => ({
  getMarket: vi.fn(async (ticker) => (ticker === "AAPL" ? [{ close: 110 }, { close: 100 }] : [])), // newest first
  agentTechnical: vi.fn(async () => ({ prediction: "down", confidence: "medium", model_horizon_days: 5 })),
}));

const renderRail = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <RightRailWatchlist currentTicker="AAPL" />
      </MemoryRouter>
    </QueryClientProvider>
  );
};

beforeEach(() => localStorage.clear());

describe("RightRailWatchlist", () => {
  it("shows the last close and the day's change of each ticker, a dash without prices", async () => {
    renderRail();
    const row = await screen.findByRole("link", { name: /AAPL.*110\.00.*\+10\.00%/ });
    expect(row).toHaveAttribute("href", "/dashboard?ticker=AAPL");
    expect(screen.getByRole("link", { name: /TSLA/ })).toHaveTextContent("TSLA——");
  });

  it("shows the forecast for the current ticker", async () => {
    renderRail();
    expect(await screen.findByText(/Bearish · medium confidence/)).toBeInTheDocument();
  });

  it("persists added ticker in localStorage", async () => {
    const user = userEvent.setup();
    renderRail();
    await user.click(screen.getByRole("button", { name: /add/i }));
    await user.type(screen.getByPlaceholderText(/ticker/i), "NVDA{enter}");
    expect(localStorage.getItem("quant-ai:watchlist")).toContain("NVDA");
  });
});
