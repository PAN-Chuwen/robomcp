import { describe, expect, it } from "vitest";
import { finishedCount, linear, passKSeries, statusSegments, ticks01 } from "./chart";

describe("linear", () => {
  it("maps the domain onto the range, also reversed (SVG y grows down)", () => {
    expect(linear([0, 1], [0, 200])(0.25)).toBe(50);
    expect(linear([0, 1], [100, 0])(0.25)).toBe(75);
  });

  it("does not divide by zero on an empty domain", () => {
    expect(Number.isFinite(linear([1, 1], [0, 10])(1))).toBe(true);
  });
});

describe("ticks01", () => {
  it("returns clean proportions from 0 to 1", () => {
    expect(ticks01(0.25)).toEqual([0, 0.25, 0.5, 0.75, 1]);
    expect(ticks01(0.1)[3]).toBe(0.3);
  });
});

describe("statusSegments", () => {
  it("orders finished outcomes before running and queued, drops empty statuses, and covers [0, 1]", () => {
    const segs = statusSegments({ queued: 23, running: 3, succeeded: 4, failed: 0, error: 0 });
    expect(segs.map((s) => [s.status, s.count])).toEqual([
      ["succeeded", 4],
      ["running", 3],
      ["queued", 23],
    ]);
    expect(segs[1].start).toBeCloseTo(4 / 30);
    const last = segs[segs.length - 1];
    expect(last.start + last.fraction).toBeCloseTo(1);
  });

  it("is empty when there are no episodes", () => {
    expect(statusSegments({})).toEqual([]);
  });

  it("counts error episodes as finished", () => {
    expect(finishedCount({ succeeded: 2, failed: 1, error: 1, queued: 6 })).toEqual({ finished: 4, total: 10 });
  });
});

describe("passKSeries", () => {
  it("sorts by k and adds the independent-trials reference p^k", () => {
    // The bare · delayed slip experiment: 16/30 succeed, repeats of a seed usually agree.
    const s = passKSeries([
      { k: 2, value: 0.4667, groups: 15 },
      { k: 1, value: 0.5333, groups: 15 },
    ]);
    expect(s.map((p) => p.k)).toEqual([1, 2]);
    expect(s[0].independent).toBeCloseTo(0.5333);
    expect(s[1].independent).toBeCloseTo(0.5333 ** 2);
    expect(s[1].value).toBeGreaterThan(s[1].independent); // failures cluster on the same seeds
  });

  it("has no reference without a pass^1 point", () => {
    expect(passKSeries([{ k: 2, value: 0.5, groups: 2 }])[0].independent).toBeNaN();
  });
});
