import { describe, expect, it } from "vitest";
import { clockToFraction, fractionToClock, labelledMarkers, STEP_S_WITHOUT_POSES, stepAtTime, stepEnds, stepSpans } from "./timeline";

describe("stepEnds", () => {
  it("uses a fixed duration per step without poses", () => {
    expect(stepEnds(null, 3)).toEqual([1, 2, 3].map((k) => k * STEP_S_WITHOUT_POSES));
  });

  it("reads each step's last frame on the playback clock", () => {
    const track = { scene: "tabletop", bodies: [], times: [0, 1, 2], clock: [0, 1.5, 3], data: [], stepStart: [0, 1, 2], stepEnd: [0, 1, 2] };
    expect(stepEnds(track, 3)).toEqual([0, 1.5, 3]);
  });
});

describe("stepSpans", () => {
  // reset 0.5 s, get_scene (instant), pick 4.7 s, place 4.6 s
  const ends = [0.5, 0.5, 5.2, 9.8];
  const spans = stepSpans(ends);

  it("covers the scrubber exactly, in order", () => {
    expect(spans[0].start).toBe(0);
    for (let s = 1; s < spans.length; s++) expect(spans[s].start).toBeCloseTo(spans[s - 1].start + spans[s - 1].width);
    const last = spans[spans.length - 1];
    expect(last.start + last.width).toBeCloseTo(1);
  });

  it("sizes long calls by duration and keeps instant calls clickable", () => {
    expect(spans[2].width).toBeGreaterThan(spans[0].width * 5);
    expect(spans[1].width).toBeGreaterThan(0.03);
  });
});

describe("clockToFraction / fractionToClock / stepAtTime", () => {
  const ends = [0.5, 0.5, 5.2, 9.8];
  const spans = stepSpans(ends);

  it("are inverse over the whole clock", () => {
    for (const t of [0, 0.25, 0.5, 1, 3, 5.2, 7, 9.8]) expect(fractionToClock(spans, clockToFraction(spans, t))).toBeCloseTo(t);
  });

  it("puts the end of a step at the end of its span", () => {
    expect(clockToFraction(spans, 5.2)).toBeCloseTo(spans[2].start + spans[2].width);
    expect(clockToFraction(spans, 99)).toBe(1);
  });

  it("finds the step being shown", () => {
    expect(stepAtTime(ends, 0)).toBe(0);
    expect(stepAtTime(ends, 0.5)).toBe(0);
    expect(stepAtTime(ends, 0.51)).toBe(2);
    expect(stepAtTime(ends, 99)).toBe(3);
  });
});

describe("labelledMarkers", () => {
  it("labels markers at least gap apart, the rest glyph only", () => {
    expect(labelledMarkers([{ at: 0.1 }, { at: 0.15 }, { at: 0.3 }, { at: 0.32 }, { at: 0.9 }], 0.12)).toEqual([true, false, true, false, true]);
  });

  it("lets a higher-priority marker take the spot", () => {
    // the scored marker wins over a divergence right next to it
    expect(labelledMarkers([{ at: 0.9 }, { at: 0.95, priority: 1 }], 0.12)).toEqual([false, true]);
    expect(labelledMarkers([], 0.1)).toEqual([]);
  });
});
