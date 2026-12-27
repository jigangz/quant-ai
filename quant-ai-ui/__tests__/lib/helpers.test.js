import { describe, expect, it } from "vitest";
import { fmtDate, fmtSigned } from "@/lib/formatters";
import { byHeadline, headlineValue, metaOf } from "@/lib/metrics";
import { changeOver, startOf } from "@/lib/ranges";

describe("ranges", () => {
  it("count back from the last bar, not from today", () => {
    expect(startOf("1M", "2026-12-24")).toBe("2026-11-24");
    expect(startOf("YTD", "2026-12-24")).toBe("2026-01-01");
  });

  it("measure from the last close before the range", () => {
    const bars = [
      { date: "2025-12-31", close: 100 }, { date: "2026-01-02", close: 200 }, { date: "2026-12-24", close: 110 },
    ];
    expect(changeOver("YTD", bars)).toBeCloseTo(10);
    expect(changeOver("1M", bars)).toBeCloseTo(-45);
    expect(changeOver("1Y", bars)).toBeNull(); // no close from before the range
    expect(changeOver("5D", [])).toBeNull();
  });
});

describe("formatters", () => {
  it("shows a plain date as that day in every time zone", () => {
    expect(fmtDate("2026-12-24")).toBe("Dec 24, 2026");
    expect(fmtDate(null)).toBe("—");
  });

  it("signs numbers, and a missing one stays missing", () => {
    expect([fmtSigned(0.28), fmtSigned(-0.12, 1), fmtSigned(null)]).toEqual(["+0.280", "-0.1", "—"]);
  });
});

describe("metrics", () => {
  const model = (id, label_type, metrics) => ({ id, label_type, metrics });

  it("puts the best model first, and one without a score last", () => {
    const auc = [model("a", "direction", {}), model("b", "direction", { test_auc: 0.5 }), model("c", "direction", { test_auc: 0.6 })];
    expect(byHeadline(auc, "direction").map((m) => m.id)).toEqual(["c", "b", "a"]);
    const qlike = [model("a", "volatility", {}), model("b", "volatility", { test_qlike: 0.4 }), model("c", "volatility", { test_qlike: 0.2 })];
    expect(byHeadline(qlike, "volatility").map((m) => m.id)).toEqual(["c", "b", "a"]); // a lower QLIKE is better
  });

  it("does not turn a missing score into 0", () => {
    expect(headlineValue(model("a", "meta_label", { test_auc: 0.9 }))).toBeNull();
    expect(metaOf({})).toEqual({ strategy: undefined, auc: null, expectedR: null });
  });
});
