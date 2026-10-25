import { describe, expect, it } from "vitest";
import { metric, summarise } from "./metrics";

const eps = [3, 12, 1, 9, 3].map((v) => ({ metrics: { tool_calls: v } }));

describe("summarise", () => {
  it("gives the nearest-rank median, p90 and total over the episodes that reported the metric", () => {
    const s = summarise([...eps, { metrics: null }, { metrics: { tool_calls: "x" } }], "tool_calls");
    expect(s).toEqual({ n: 5, median: 3, p90: 12, total: 28 });
  });

  it("is empty when nothing reported it", () => {
    expect(summarise([{ metrics: {} }], "seconds")).toEqual({ n: 0, median: null, p90: null, total: 0 });
  });
});

describe("metric", () => {
  it("reads finite numbers only", () => {
    expect(metric({ metrics: { seconds: 11.3 } }, "seconds")).toBe(11.3);
    expect(metric({ metrics: { seconds: Number.NaN } }, "seconds")).toBeNull();
    expect(metric({}, "seconds")).toBeNull();
  });
});
