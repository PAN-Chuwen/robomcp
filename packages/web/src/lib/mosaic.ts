// The paired 2×2 of a comparison as a mosaic: columns split by the baseline's outcome, each column split by the
// candidate's, so every cell's area is proportional to its count of (task, seed, repeat) pairs. The two
// discordant cells (only one side succeeded) are the only evidence McNemar's test uses.

export type PairCell = "both" | "only_baseline" | "only_candidate" | "neither";

export interface PairCounts {
  both: number;
  only_baseline: number;
  only_candidate: number;
  neither: number;
}

export interface MosaicRect {
  key: PairCell;
  count: number;
  x: number; // fractions of the square
  y: number;
  w: number;
  h: number;
}

export function mosaic(c: PairCounts): { n: number; split: number; rects: MosaicRect[] } {
  const n = c.both + c.only_baseline + c.only_candidate + c.neither;
  if (n === 0) return { n, split: 0, rects: [] };
  const left = c.both + c.only_baseline; // baseline succeeded
  const right = c.only_candidate + c.neither; // baseline failed
  const split = left / n;
  const col = (top: PairCell, bottom: PairCell, x: number, w: number, total: number): MosaicRect[] => {
    if (total === 0 || w === 0) return [];
    const t = c[top] / total;
    return [
      { key: top, count: c[top], x, y: 0, w, h: t },
      { key: bottom, count: c[bottom], x, y: t, w, h: 1 - t },
    ].filter((r) => r.count > 0);
  };
  return {
    n,
    split,
    rects: [...col("both", "only_baseline", 0, split, left), ...col("only_candidate", "neither", split, 1 - split, right)],
  };
}

/** Candidate minus baseline success rate over the pairs (the effect McNemar tests), as a proportion. */
export function pairedDelta(c: PairCounts): number | null {
  const n = c.both + c.only_baseline + c.only_candidate + c.neither;
  return n ? (c.only_candidate - c.only_baseline) / n : null;
}
