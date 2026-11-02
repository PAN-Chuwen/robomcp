// Experiments grouped by task suite, and the per-suite comparison of harness designs: one row per experiment
// (success, cost, failure codes), a task × harness matrix, and the reliability-vs-cost chart with its Pareto
// front. Harnesses are labelled by their agent-version name and config, never by a hard-coded list of modes.

import { linear } from "./chart";
import { shortId } from "./format";
import { metric } from "./metrics";

export interface TaskTallyLike {
  task_key: string;
  successes: number;
  scored: number;
  episodes: number;
  success_rate?: number | null;
}

export interface ExperimentLike {
  id: string;
  name?: string | null;
  created_at: string;
  suite_version_id: string;
  agent_version_id: string;
  status: string;
  seeds: number[];
  repeats: number;
  results: {
    successes: number;
    scored: number;
    episodes: number;
    success_rate?: number | null;
    wilson_95: number[];
    per_task: TaskTallyLike[];
  };
}

export interface SuiteLike {
  id: string;
  suite_name: string;
  version: number;
  tasks: Record<string, unknown>[];
}

export interface AgentLike {
  id: string;
  name: string;
  version: number;
  config: Record<string, unknown>;
}

export interface EpisodeMetricsLike {
  task_key: string;
  seed: number;
  repeat_index: number;
  status: string;
  metrics?: Record<string, unknown> | null;
}

// --- grouping ------------------------------------------------------------------------------------------------

export interface SuiteGroup<E extends ExperimentLike = ExperimentLike> {
  name: string;
  /** Suite versions the experiments ran, ascending. */
  versions: number[];
  /** Task keys in the order of the newest version that has experiments; tasks only older versions had follow. */
  tasks: string[];
  /** Task specs of that newest version (for perturbation labels). */
  taskSpecs: Record<string, unknown>[];
  /** Newest first; reruns of the same harness stay separate rows. */
  experiments: E[];
  latest: string;
}

const byNewest = (a: { created_at: string }, b: { created_at: string }) =>
  Date.parse(b.created_at) - Date.parse(a.created_at);

/** Experiments grouped by suite name (all versions of a suite together), newest suite activity first. */
export function groupBySuite<E extends ExperimentLike>(experiments: E[], suites: SuiteLike[]): SuiteGroup<E>[] {
  const suiteOf = new Map(suites.map((s) => [s.id, s]));
  const groups = new Map<string, { exps: E[]; versions: Map<number, SuiteLike> }>();
  for (const e of experiments) {
    const s = suiteOf.get(e.suite_version_id);
    const name = s?.suite_name ?? `suite ${shortId(e.suite_version_id)}`;
    const g = groups.get(name) ?? { exps: [] as E[], versions: new Map<number, SuiteLike>() };
    g.exps.push(e);
    if (s) g.versions.set(s.version, s);
    groups.set(name, g);
  }
  return [...groups.entries()]
    .map(([name, g]) => {
      const exps = [...g.exps].sort(byNewest);
      const versions = [...g.versions.keys()].sort((a, b) => a - b);
      const newest = versions.length ? g.versions.get(versions[versions.length - 1])! : null;
      const tasks = (newest?.tasks ?? []).map((t) => String(t.key ?? "")).filter(Boolean);
      for (const v of versions) {
        for (const t of g.versions.get(v)!.tasks) {
          const k = String(t.key ?? "");
          if (k && !tasks.includes(k)) tasks.push(k);
        }
      }
      for (const e of exps) for (const t of e.results.per_task) if (!tasks.includes(t.task_key)) tasks.push(t.task_key);
      return { name, versions, tasks, taskSpecs: newest?.tasks ?? [], experiments: exps, latest: exps[0].created_at };
    })
    .sort((a, b) => byNewest({ created_at: a.latest }, { created_at: b.latest }) || a.name.localeCompare(b.name));
}

/** URL segment for a suite name (and back), so names with spaces or slashes survive the route. */
export const suiteSlug = (name: string) => encodeURIComponent(name);
export function suiteFromSlug(slug: string): string {
  try {
    return decodeURIComponent(slug);
  } catch {
    return slug;
  }
}

// --- labels --------------------------------------------------------------------------------------------------

/** An agent config as short text: `mode=bare · reobserve · recovery=guided`; true flags by name, false / null left out. */
export function configText(config: Record<string, unknown>): string {
  return Object.entries(config)
    .filter(([, v]) => v !== false && v !== null && v !== undefined)
    .map(([k, v]) => (v === true ? k : typeof v === "object" ? `${k}=${JSON.stringify(v)}` : `${k}=${v}`))
    .join(" · ");
}

/** Every perturbation the suite's tasks apply, as chips: `slip 0.5 · delayed`, `perception colour-depth`, … */
export function perturbationChips(tasks: Record<string, unknown>[]): string[] {
  const seen = new Map<string, number>();
  for (const t of tasks) {
    const p = t.perturbations;
    if (!p || typeof p !== "object") continue;
    const { slip, slip_mode, ...rest } = p as Record<string, unknown>;
    const labels: string[] = [];
    if (typeof slip === "number" && slip > 0) labels.push(`slip ${slip}${typeof slip_mode === "string" ? ` · ${slip_mode}` : ""}`);
    for (const [k, v] of Object.entries(rest)) {
      if (v === null || v === undefined || v === false) continue;
      labels.push(typeof v === "string" || typeof v === "number" ? `${k.replaceAll("_", " ")} ${v}` : k.replaceAll("_", " "));
    }
    for (const l of new Set(labels)) seen.set(l, (seen.get(l) ?? 0) + 1);
  }
  return [...seen.entries()].map(([l, n]) => (n === tasks.length ? l : `${l} (${n}/${tasks.length} tasks)`));
}

// --- harness rows ----------------------------------------------------------------------------------------------

/**
 * Baselines: the plain presets with nothing switched on but run limits. A new harness has to beat these to be worth
 * its design, so pages draw them as reference, not as contenders.
 */
const BASELINE_MODES = new Set(["bare", "verify"]);
const RUN_LIMITS = new Set(["mode", "model", "max_turns", "max_verify"]);

export function isBaseline(config: Record<string, unknown> | undefined): boolean {
  if (!config || !BASELINE_MODES.has(String(config.mode))) return false;
  return Object.keys(config).every((k) => RUN_LIMITS.has(k));
}

export interface FailureCount {
  code: string;
  count: number; // tool results with this code, over all episodes
  episodes: number; // episodes with at least one
}

export interface HarnessRow {
  id: string;
  name: string; // experiment name, or its short id
  harness: string; // agent-version name
  version: number | null;
  config: string;
  /** A plain bare / verify preset: drawn as reference (see isBaseline). */
  baseline: boolean;
  created_at: string;
  status: string;
  rate: number | null;
  lo: number;
  hi: number;
  successes: number;
  scored: number;
  episodes: number;
  /** Means over scored episodes that reported the metric; null when none did. */
  meanTokens: number | null;
  meanToolCalls: number | null;
  meanSeconds: number | null;
  failures: FailureCount[];
}

const SCORED = new Set(["succeeded", "failed"]);

function mean(values: (number | null)[]): number | null {
  const v = values.filter((x): x is number => x !== null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

/** Failure codes the tools returned (episode metric `failures`), summed over episodes, most frequent first. */
export function failureCounts(episodes: EpisodeMetricsLike[]): FailureCount[] {
  const out = new Map<string, FailureCount>();
  for (const e of episodes) {
    const f = e.metrics?.failures;
    if (!f || typeof f !== "object") continue;
    for (const [code, n] of Object.entries(f as Record<string, unknown>)) {
      if (typeof n !== "number" || n <= 0) continue;
      const c = out.get(code) ?? { code, count: 0, episodes: 0 };
      c.count += n;
      c.episodes += 1;
      out.set(code, c);
    }
  }
  return [...out.values()].sort((a, b) => b.count - a.count || a.code.localeCompare(b.code));
}

export function harnessRow(e: ExperimentLike, agent: AgentLike | undefined, episodes: EpisodeMetricsLike[]): HarnessRow {
  const scored = episodes.filter((ep) => SCORED.has(ep.status));
  const r = e.results;
  return {
    id: e.id,
    name: e.name ?? shortId(e.id),
    harness: agent?.name ?? shortId(e.agent_version_id),
    version: agent?.version ?? null,
    config: agent ? configText(agent.config) : "",
    baseline: isBaseline(agent?.config),
    created_at: e.created_at,
    status: e.status,
    rate: r.scored ? (r.success_rate ?? r.successes / r.scored) : null,
    lo: r.wilson_95[0] ?? 0,
    hi: r.wilson_95[1] ?? 1,
    successes: r.successes,
    scored: r.scored,
    episodes: r.episodes,
    meanTokens: mean(scored.map((ep) => metric(ep, "prompt_tokens"))),
    meanToolCalls: mean(scored.map((ep) => metric(ep, "tool_calls"))),
    meanSeconds: mean(scored.map((ep) => metric(ep, "seconds"))),
    failures: failureCounts(scored),
  };
}

// --- task × harness matrix ---------------------------------------------------------------------------------------

export interface MatrixCell {
  task: string;
  successes: number;
  scored: number;
  episodes: number;
  rate: number | null;
}

/** One row per experiment, one cell per task (in `tasks` order); a task the experiment never ran has scored 0. */
export function taskMatrix(experiments: ExperimentLike[], tasks: string[]): { id: string; cells: MatrixCell[] }[] {
  return experiments.map((e) => ({
    id: e.id,
    cells: tasks.map((task) => {
      const t = e.results.per_task.find((x) => x.task_key === task);
      const scored = t?.scored ?? 0;
      return {
        task,
        successes: t?.successes ?? 0,
        scored,
        episodes: t?.episodes ?? 0,
        rate: scored ? (t?.success_rate ?? t!.successes / scored) : null,
      };
    }),
  }));
}

/**
 * Fill strength of a matrix cell: failures are what the eye should find, so a perfect cell is a faint good tint
 * and the strength of the bad tint grows with the failure rate.
 */
export function cellTone(rate: number | null): { tone: "good" | "bad" | "none"; alpha: number } {
  if (rate === null) return { tone: "none", alpha: 0 };
  if (rate >= 1) return { tone: "good", alpha: 0.16 };
  return { tone: "bad", alpha: Number((0.18 + 0.62 * (1 - rate)).toFixed(3)) };
}

/** The seed to race for a (task, experiment) cell: the first seed where it failed, else its first seed. */
export function interestingSeed(episodes: EpisodeMetricsLike[], task: string, seeds: number[]): number | null {
  const failed = episodes
    .filter((e) => e.task_key === task && e.status === "failed")
    .sort((a, b) => a.seed - b.seed || a.repeat_index - b.repeat_index)[0];
  if (failed) return failed.seed;
  return seeds[0] ?? null;
}

// --- reliability vs cost ---------------------------------------------------------------------------------------

/** 0, step, …, top with a 1-2-2.5-5 step, covering max in about `count` intervals. */
export function niceTicks(max: number, count = 4): number[] {
  if (!(max > 0) || !Number.isFinite(max)) return [0, 1];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw - 1e-12) ?? 10 * mag;
  const out: number[] = [];
  for (let v = 0; v < max + step - 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  if (out[out.length - 1] < max) out.push(Number((out[out.length - 1] + step).toPrecision(12)));
  return out;
}

export interface CostPoint {
  id: string;
  x: number; // mean prompt tokens per episode
  rate: number;
  lo: number;
  hi: number;
}

/**
 * The Pareto front: points no other point beats on both axes (at most as many tokens and at least the success
 * rate, strictly better on one). Everything else is dominated: some harness is as reliable for less, or more
 * reliable for the same.
 */
export function paretoFront(points: CostPoint[]): Set<string> {
  const front = new Set<string>();
  for (const p of points) {
    const dominated = points.some((q) => q.id !== p.id && q.x <= p.x && q.rate >= p.rate && (q.x < p.x || q.rate > p.rate));
    if (!dominated) front.add(p.id);
  }
  return front;
}

/** For a dominated point, the cheapest point that dominates it (what to run instead). */
export function dominatedBy<P extends CostPoint>(points: P[], id: string): P | null {
  const p = points.find((x) => x.id === id);
  if (!p) return null;
  const better = points.filter((q) => q.id !== p.id && q.x <= p.x && q.rate >= p.rate && (q.x < p.x || q.rate > p.rate));
  return better.sort((a, b) => a.x - b.x || b.rate - a.rate)[0] ?? null;
}

export interface CostChart {
  width: number;
  height: number;
  plot: { left: number; top: number; right: number; bottom: number };
  xTicks: { v: number; x: number }[];
  yTicks: { v: number; y: number }[];
  points: (CostPoint & { cx: number; cy: number; y0: number; y1: number; front: boolean })[];
  /** The front as a step line, cheapest first: each point holds its rate until the next, better one. */
  frontPath: string;
  /** The success rate at the bottom of the y axis (0 unless the axis was zoomed). */
  yFloor: number;
}

/**
 * Where the rate axis can start so the points are not squeezed into the top strip: the lowest Wilson bound, rounded
 * down to 10%, when every bound is at or above 50%; otherwise 0. Whiskers always stay fully inside.
 */
export function rateFloor(points: CostPoint[]): number {
  if (!points.length) return 0;
  const lo = Math.min(...points.map((p) => Math.min(p.lo, p.rate)));
  return lo >= 0.5 ? Math.floor(lo * 10 + 1e-9) / 10 : 0;
}

export function costChart(points: CostPoint[], width = 640, height = 320, pad = { l: 44, r: 16, t: 14, b: 36 }, yFloor = 0): CostChart {
  const xs = niceTicks(Math.max(...points.map((p) => p.x), 1));
  const plot = { left: pad.l, top: pad.t, right: width - pad.r, bottom: height - pad.b };
  const x = linear([0, xs[xs.length - 1]], [plot.left, plot.right]);
  const y = linear([yFloor, 1], [plot.bottom, plot.top]);
  const step = 1 - yFloor <= 0.5 ? 0.1 : 0.25;
  const yTicks: number[] = [];
  for (let v = 1; v >= yFloor - 1e-9; v -= step) yTicks.unshift(Math.round(v * 100) / 100);
  const front = paretoFront(points);
  const placed = points.map((p) => ({ ...p, cx: x(p.x), cy: y(p.rate), y0: y(p.lo), y1: y(p.hi), front: front.has(p.id) }));
  const f = placed.filter((p) => p.front).sort((a, b) => a.cx - b.cx);
  let frontPath = "";
  f.forEach((p, i) => {
    frontPath += i === 0 ? `M${p.cx.toFixed(1)},${p.cy.toFixed(1)}` : `H${p.cx.toFixed(1)}V${p.cy.toFixed(1)}`;
  });
  if (f.length) frontPath += `H${plot.right.toFixed(1)}`;
  return {
    width,
    height,
    plot,
    xTicks: xs.map((v) => ({ v, x: x(v) })),
    yTicks: yTicks.map((v) => ({ v, y: y(v) })),
    points: placed,
    frontPath,
    yFloor,
  };
}

/** Compact token count: 812, 6.1k, 63k (rounded). */
export function formatTokens(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return "—";
  if (v < 1000) return String(Math.round(v));
  if (v < 10_000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v / 1000)}k`;
}

/**
 * Short, distinct labels for a suite's experiments: the harness name, plus what sets a rerun apart when several
 * experiments share a harness (the parts of the experiment name the other runs of that harness do not have, e.g.
 * "bare · step 4"), falling back to the creation date.
 */
export function runLabels(rows: { id: string; name: string; harness: string; created_at: string }[]): Map<string, string> {
  const out = new Map<string, string>();
  const byHarness = new Map<string, typeof rows>();
  for (const r of rows) byHarness.set(r.harness, [...(byHarness.get(r.harness) ?? []), r]);
  for (const [harness, runs] of byHarness) {
    if (runs.length === 1) {
      out.set(runs[0].id, harness);
      continue;
    }
    const parts = runs.map((r) => r.name.split(" · ").map((p) => p.trim()).filter(Boolean));
    const common = parts[0].filter((p) => parts.every((ps) => ps.includes(p)));
    const used = new Set<string>();
    runs.forEach((r, i) => {
      const extra = parts[i].filter((p) => !common.includes(p) && p !== harness).join(" · ");
      let label = extra ? `${harness} · ${extra}` : `${harness} · ${r.created_at.slice(5, 10)}`;
      if (used.has(label)) label = `${label} (${r.id.slice(0, 4)})`;
      used.add(label);
      out.set(r.id, label);
    });
  }
  return out;
}

/**
 * Label positions for chart points: right of the point (left near the right edge), pushed down in `gap` steps
 * while they would overlap a label already placed nearby or one of the `obstacles` (other marks, as boxes of
 * half-size `mark` around their centres). Returns y and anchor per point, in input order.
 */
export function layoutLabels(
  points: { cx: number; cy: number }[],
  right: number,
  { gap = 13, width = 130, obstacles = [] as { cx: number; cy: number }[], mark = [0, 0] as [number, number] } = {},
): { x: number; y: number; anchor: "start" | "end" }[] {
  const placed: { x0: number; x1: number; y: number }[] = [];
  const order = points.map((p, i) => ({ p, i })).sort((a, b) => a.p.cy - b.p.cy || a.p.cx - b.p.cx);
  const out: { x: number; y: number; anchor: "start" | "end" }[] = new Array(points.length);
  for (const { p, i } of order) {
    const anchor = p.cx + width > right ? "end" : "start";
    const x = anchor === "start" ? p.cx + 9 : p.cx - 9;
    const [x0, x1] = anchor === "start" ? [x, x + width] : [x - width, x];
    let y = p.cy + 4;
    const hits = (yy: number) =>
      placed.some((q) => q.x0 < x1 && x0 < q.x1 && Math.abs(q.y - yy) < gap) ||
      obstacles.some((o) => o.cx + mark[0] > x0 && o.cx - mark[0] < x1 && Math.abs(o.cy + 4 - yy) < gap / 2 + mark[1]);
    for (let tries = 0; hits(y) && tries < 50; tries++) y += gap;
    placed.push({ x0, x1, y });
    out[i] = { x, y, anchor };
  }
  return out;
}
