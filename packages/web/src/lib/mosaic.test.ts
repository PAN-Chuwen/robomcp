import { describe, expect, it } from "vitest";
import { mosaic, pairedDelta } from "./mosaic";

describe("mosaic", () => {
  it("makes every cell's area proportional to its count", () => {
    const c = { both: 16, only_baseline: 0, only_candidate: 14, neither: 0 }; // bare → verify
    const m = mosaic(c);
    expect(m.n).toBe(30);
    expect(m.split).toBeCloseTo(16 / 30);
    for (const r of m.rects) expect(r.w * r.h).toBeCloseTo(r.count / 30);
    expect(m.rects.map((r) => r.key)).toEqual(["both", "only_candidate"]); // empty cells are dropped
  });

  it("tiles the unit square without overlap", () => {
    const m = mosaic({ both: 5, only_baseline: 2, only_candidate: 3, neither: 6 });
    expect(m.rects.reduce((a, r) => a + r.w * r.h, 0)).toBeCloseTo(1);
    const left = m.rects.filter((r) => r.x === 0);
    expect(left.map((r) => r.key)).toEqual(["both", "only_baseline"]);
    expect(left[1].y).toBeCloseTo(left[0].h);
  });

  it("is empty without pairs", () => {
    expect(mosaic({ both: 0, only_baseline: 0, only_candidate: 0, neither: 0 })).toEqual({ n: 0, split: 0, rects: [] });
  });
});

describe("pairedDelta", () => {
  it("is the difference in success rate over the paired episodes", () => {
    expect(pairedDelta({ both: 16, only_baseline: 0, only_candidate: 14, neither: 0 })).toBeCloseTo(14 / 30);
    expect(pairedDelta({ both: 1, only_baseline: 2, only_candidate: 0, neither: 1 })).toBe(-0.5);
    expect(pairedDelta({ both: 0, only_baseline: 0, only_candidate: 0, neither: 0 })).toBeNull();
  });
});
