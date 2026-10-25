// Scales and series for the hand-written SVG charts (forest plots, pass^k curve, progress bar). Pure, so the
// geometry is tested without rendering.

/** A linear map from a domain to a range (either may be reversed). */
export function linear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (v: number) => r0 + ((v - d0) / span) * (r1 - r0);
}

/** Proportion ticks 0, step, …, 1 (rounded so 0.1 + 0.2 never prints as 0.30000000000000004). */
export function ticks01(step = 0.25): number[] {
  const out: number[] = [];
  for (let k = 0; k * step <= 1 + 1e-9; k++) out.push(Number((k * step).toFixed(6)));
  return out;
}

// --- status progress -----------------------------------------------------------------------------------------

export const STATUS_ORDER = ["succeeded", "failed", "error", "running", "queued"] as const;
export type EpisodeStatus = (typeof STATUS_ORDER)[number];

export interface Segment {
  status: EpisodeStatus;
  count: number;
  start: number; // fraction of the total where the segment begins
  fraction: number;
}

/** Stacked segments for a status bar: finished outcomes first, then running, then queued; empty ones dropped. */
export function statusSegments(byStatus: Record<string, number>): Segment[] {
  const total = STATUS_ORDER.reduce((n, s) => n + (byStatus[s] ?? 0), 0);
  if (total === 0) return [];
  let start = 0;
  const out: Segment[] = [];
  for (const status of STATUS_ORDER) {
    const count = byStatus[status] ?? 0;
    if (!count) continue;
    out.push({ status, count, start, fraction: count / total });
    start += count / total;
  }
  return out;
}

/** Finished (succeeded + failed + error) over all episodes. */
export function finishedCount(byStatus: Record<string, number>): { finished: number; total: number } {
  const total = STATUS_ORDER.reduce((n, s) => n + (byStatus[s] ?? 0), 0);
  const finished = (byStatus.succeeded ?? 0) + (byStatus.failed ?? 0) + (byStatus.error ?? 0);
  return { finished, total };
}

// --- pass^k --------------------------------------------------------------------------------------------------

export interface PassKPoint {
  k: number;
  value: number;
  groups: number;
  /** p^k with p = pass^1: what pass^k would be if every trial were an independent draw at the overall rate. */
  independent: number;
}

/**
 * The pass^k curve sorted by k, with the independence reference. If every trial were an independent draw at
 * the overall rate p, the estimator's expectation is exactly p^k. Groups with different rates can only lift the
 * curve above that (Jensen: mean of p_g^k >= (mean p_g)^k), so the gap to the reference measures how much the
 * failures concentrate on the same (task, seed) groups; a point below it is sampling noise.
 */
export function passKSeries(passK: { k: number; value: number; groups: number }[]): PassKPoint[] {
  const sorted = [...passK].sort((a, b) => a.k - b.k);
  const p1 = sorted.find((p) => p.k === 1)?.value ?? null;
  return sorted.map((p) => ({ ...p, independent: p1 === null ? Number.NaN : p1 ** p.k }));
}
