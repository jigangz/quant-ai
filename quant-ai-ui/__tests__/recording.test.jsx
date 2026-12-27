/**
 * Every page, shown from public/snapshot.json: answers the API really gave.
 * A field the pages read by the wrong name shows up here as a hole, a crash or a missing number.
 */
import { readFileSync } from "node:fs";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "@/App";
import Providers from "@/app/Providers";
import { FEATURES } from "@/lib/features";
import { as_of as knownDate } from "@/api/snapshot-date.json";

const { as_of: asOf, responses } = JSON.parse(readFileSync("public/snapshot.json", "utf-8"));
const close = (ticker) => responses[`GET /data/market?ticker=${ticker}&limit=260`][0].close.toFixed(2);
const user = userEvent.setup();

beforeAll(() => {
  vi.stubGlobal("fetch", async (url) => {
    if (url === "/snapshot.json") return { ok: true, json: async () => ({ as_of: asOf, responses }) };
    throw new TypeError("Failed to fetch"); // the API is asleep
  });
});
beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("quant-ai:tour-done", "1");
});

function visit(path) {
  window.history.pushState({}, "", path);
  render(<Providers><App /></Providers>);
}

/** The page is complete: no spinner left, no hole where a value should be, nothing crashed, nothing missing. */
async function expectComplete() {
  await vi.waitFor(() => expect(document.body.textContent).not.toMatch(/Loading|Scoring|Running/), 3000);
  expect(document.body.textContent).not.toMatch(/undefined|NaN|\bnull\b|\[object|Something broke|not part of the recorded demo/);
  expect(screen.getByRole("note")).toHaveTextContent(`data through ${asOf}`);
}

describe("the site while the API is asleep", () => {
  it("knows the day of the recording before it is loaded", () => expect(knownDate).toBe(asOf));

  it.each(Object.keys(FEATURES))("trains new %s models on what the recorded ones learned from", (target) => {
    const models = responses["GET /models?status=active&limit=50"].models.filter((m) => m.label_type === target);
    expect(models).toHaveLength(3);
    for (const model of models) expect(model.feature_groups).toEqual(FEATURES[target]);
  });

  it.each(["/screener", "/", "/no-such-page"])("screener, at %s", async (path) => {
    visit(path);
    expect(await screen.findByText(`$${close("NVDA")}`)).toBeInTheDocument();
    expect(screen.getAllByRole("row")).toHaveLength(11);
    await expectComplete();
  });

  it("ranking and its back-test", async () => {
    visit("/ranking");
    const [first] = responses["GET /predict/ranking?top_n=100"].rankings;
    expect(await screen.findByText(first.ticker)).toBeInTheDocument();
    expect(await screen.findByText(/44 rebalances$/)).toBeInTheDocument();
    await expectComplete();
  });

  it.each(["AAPL", "TSLA", "WMT", "SNAP"])("dashboard of %s", async (ticker) => {
    visit(`/dashboard?ticker=${ticker}`);
    const key = `POST /agents/technical {"include_shap":true,"model_id":null,"ticker":"${ticker}","top_features":5}`;
    expect(await screen.findByText(`P(up) ${responses[key].probability.toFixed(2)}`)).toBeInTheDocument();
    expect(await screen.findAllByText(close(ticker))).not.toHaveLength(0);
    expect(await screen.findByText(/where 0.5 is a coin flip/)).toBeInTheDocument();
    expect(await screen.findByText(ticker === "SNAP" ? /No volatility model/ : /off by \d+ points on average/)).toBeInTheDocument();
    await expectComplete();
  });

  it("dashboard of a stock that was not recorded says why it is empty", async () => {
    visit("/dashboard?ticker=ZZZZ");
    expect(await screen.findByText(/live server is asleep/, {}, { timeout: 3000 })).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/undefined|NaN|Something broke/);
  });

  it("portfolio", async () => {
    visit("/portfolio");
    expect(await screen.findByText(/Strongest signal/)).toBeInTheDocument();
    await expectComplete();
  });

  it("strategy back-tests with their default parameters", async () => {
    visit("/strategy");
    for (const name of ["ma_crossover", "rsi_strategy", "bollinger_breakout"]) {
      await user.click((await screen.findAllByText(name))[0]);
      await user.click(await screen.findByRole("button", { name: /run backtest/i }));
      expect(await screen.findByText(new RegExp(`${name} on AAPL.*became`))).toBeInTheDocument();
      await expectComplete();
    }
  });

  it("paper trading shows the account; an order needs the live server", async () => {
    visit("/trading?ticker=NVDA&side=buy");
    expect(await screen.findAllByText("$100000.00")).toHaveLength(2);
    await expectComplete();
    await user.click(screen.getByRole("button", { name: /place buy/i }));
    expect(await screen.findByText(/live server is asleep/)).toBeInTheDocument();
  });

  it("training: models and runs", async () => {
    visit("/training");
    await user.click(await screen.findByRole("tab", { name: "Models" }));
    expect(await screen.findByText(/Promoted/)).toBeInTheDocument();
    await expectComplete();
    await user.click(screen.getByRole("tab", { name: "Runs" }));
    expect(await screen.findAllByText("completed")).not.toHaveLength(0);
    expect(screen.queryAllByText("—")).toEqual([]); // every run says when it started and how good it is
    await expectComplete();
  });

  it("explain", async () => {
    visit("/explain");
    const [top] = responses["GET /explain?ticker=AAPL"].data.top_features;
    expect((await screen.findAllByText(new RegExp(`^${top.feature}`))).length).toBeGreaterThan(0);
    await expectComplete();
  });

  it("signal console: every cell of the matrix opens its score", async () => {
    visit("/signal-console");
    const cells = await vi.waitFor(() => {
      const found = document.querySelectorAll("[data-cell]");
      expect(found).toHaveLength(9);
      return [...found];
    });
    for (const cell of cells) {
      await user.click(cell);
      expect(await screen.findByText(/Reliability score|silent at the latest close/)).toBeInTheDocument();
      await expectComplete();
    }
  });

  it("leaderboard", async () => {
    visit("/leaderboard");
    for (const tab of ["Volatility", "Meta-Label", "Ranking", "Direction"]) {
      await user.click(await screen.findByRole("button", { name: tab }));
      expect((await screen.findAllByRole("row")).length).toBeGreaterThan(1);
      await expectComplete();
    }
  });

  it("ablation", async () => {
    visit("/ablation");
    await user.click(await screen.findByRole("button", { name: /run ablation/i }));
    expect(await screen.findByText(/helps .* most/)).toBeInTheDocument();
    await expectComplete();
  });
});
