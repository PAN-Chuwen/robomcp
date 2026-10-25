// Per-episode metrics (from the worker) summarised over an experiment: what a run costs, not only whether it
// succeeded.

export interface MetricSummary {
  n: number; // episodes that reported the metric
  median: number | null;
  p90: number | null;
  total: number;
}

const numeric = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Nearest-rank quantile of sorted values. */
function quantile(sorted: number[], q: number): number | null {
  if (!sorted.length) return null;
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
}

export function summarise(episodes: { metrics?: Record<string, unknown> | null }[], key: string): MetricSummary {
  const values = episodes.map((e) => numeric(e.metrics?.[key])).filter((v): v is number => v !== null).sort((a, b) => a - b);
  return {
    n: values.length,
    median: quantile(values, 0.5),
    p90: quantile(values, 0.9),
    total: values.reduce((s, v) => s + v, 0),
  };
}

/** A metric of one episode as a number, or null when the episode has not reported it. */
export function metric(e: { metrics?: Record<string, unknown> | null }, key: string): number | null {
  return numeric(e.metrics?.[key]);
}
