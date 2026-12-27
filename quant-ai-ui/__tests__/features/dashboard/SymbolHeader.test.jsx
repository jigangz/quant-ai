import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, it, expect } from "vitest";
import { SymbolHeader } from "@/features/dashboard/SymbolHeader";

const show = (props) => render(<MemoryRouter><SymbolHeader ticker="AAPL" {...props} /></MemoryRouter>);

describe("SymbolHeader", () => {
  it("renders ticker, price, change, the day of the close and the model behind the forecast", () => {
    show({
      price: 270.23,
      change: 2.59,
      changePct: 0.97,
      lastUpdate: "2026-12-24",
      model: { model_type: "xgboost", created_at: "2026-06-12T08:58:19" },
    });
    expect(screen.getByRole("heading", { name: "AAPL" })).toBeInTheDocument();
    expect(screen.getByText("270.23")).toBeInTheDocument();
    expect(screen.getByText("+2.59 (+0.97%)").className).toMatch(/text-up/);
    expect(screen.getByText("Close of Dec 24, 2026")).toBeInTheDocument(); // in every time zone
    expect(screen.getByText(/trained Jun 12, 2026/)).toBeInTheDocument();
  });

  it("shows a loss in the down color", () => {
    show({ price: 270.23, change: -2.59, changePct: -0.95 });
    expect(screen.getByText("-2.59 (-0.95%)").className).toMatch(/text-down/);
  });
});
