// The race: the same (task, seed, repeat) replayed side by side, one lane per experiment, on one playback clock.
// Lanes are built on the server from each episode's trace + episode log, so the client gets per-step labels,
// running counts and belief ghosts instead of raw logs. A lane that has finished holds its last frame.

import { type BeliefGhost, type BeliefStep, beliefTrack, ghostsAt } from "./belief";
import type { Scene, StepDiff } from "./diff";
import type { PoseTrack } from "./poses";
import type { Run } from "./run";
import { objectColour, sceneViewBox, type ViewBox } from "./scene-geometry";
import { stepAtTime, stepEnds } from "./timeline";

export interface LaneStep {
  step: number;
  tool: string;
  args: string; // compact JSON of the call's arguments, shortened
  by: "executor" | "harness" | null;
  ok: boolean | null;
  code: string | null; // the tool's failure code when ok is false (`unreachable`, …), or "blocked"
  /** Executor tool calls so far, including this one (what the episode's tool_calls metric counts). */
  toolCalls: number;
  ghosts: BeliefGhost[];
  // for the top-down fallback
  truth: Scene;
  diff: StepDiff;
  belief: BeliefStep;
}

export interface Lane {
  steps: LaneStep[];
  /** End of every step on the playback clock (see timeline.ts). */
  ends: number[];
  start: number;
  end: number;
  box: ViewBox | null;
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Call arguments as short text: `{"object_name":"red_cube"}` → `object_name: red_cube`. */
export function argsText(args: Record<string, unknown>, max = 44): string {
  const text = Object.entries(args)
    .map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/** The failure code of a skill result that failed: its `error`, "blocked" for the safety gate, else "failed". */
export function stepCode(observation: unknown, ok: boolean | null, blocked: boolean): string | null {
  if (blocked) return "blocked";
  if (ok !== false) return null;
  return isObj(observation) && typeof observation.error === "string" && observation.error ? observation.error : "failed";
}

export function raceLane(run: Run, poses: PoseTrack | null): Lane {
  const belief = beliefTrack(run);
  const ends = stepEnds(poses, run.steps.length);
  let toolCalls = 0;
  const steps = run.steps.map((s, i): LaneStep => {
    if (s.by === "executor") toolCalls += 1;
    return {
      step: s.step,
      tool: s.tool,
      args: argsText(s.args),
      by: s.by,
      ok: s.diff.ok,
      code: stepCode(s.observation, s.diff.ok, s.diff.blocked),
      toolCalls,
      ghosts: ghostsAt(belief, run, i, objectColour),
      truth: s.truth,
      diff: s.diff,
      belief: belief.steps[i],
    };
  });
  return {
    steps,
    ends,
    start: poses?.clock[0] ?? 0,
    end: ends[ends.length - 1] ?? 0,
    box: steps.length ? sceneViewBox(steps.map((s) => s.truth)) : null,
  };
}

/** Which step a lane shows at playback time t, and whether its episode is over by then. */
export function laneAt(lane: Pick<Lane, "ends" | "end">, t: number): { index: number; finished: boolean } {
  if (!lane.ends.length) return { index: -1, finished: true };
  return { index: stepAtTime(lane.ends, t), finished: t >= lane.end - 1e-6 };
}

/** The shared clock runs until the longest lane has finished. */
export function raceDuration(lanes: (Pick<Lane, "end"> | null)[]): number {
  return Math.max(0, ...lanes.map((l) => l?.end ?? 0));
}

// --- which experiments race ----------------------------------------------------------------------------------

export const MAX_LANES = 4;

/**
 * The experiments to race: the requested ids that belong to the suite (in the order asked, at most four), or by
 * default the newest experiment of each distinct agent version, newest first.
 * @param experiments the suite's experiments, newest first
 */
export function pickRaceExperiments<E extends { id: string; agent_version_id: string }>(
  experiments: E[],
  requested: string[],
  max = MAX_LANES,
): E[] {
  const byId = new Map(experiments.map((e) => [e.id, e]));
  const asked = [...new Set(requested)].map((id) => byId.get(id)).filter((e): e is E => e !== undefined);
  if (asked.length) return asked.slice(0, max);
  const seen = new Set<string>();
  const out: E[] = [];
  for (const e of experiments) {
    if (seen.has(e.agent_version_id)) continue;
    seen.add(e.agent_version_id);
    out.push(e);
    if (out.length === max) break;
  }
  return out;
}

/** Seeds and repeats on offer: the union over the racing experiments. */
export function raceSpace(experiments: { seeds: number[]; repeats: number }[]): { seeds: number[]; repeats: number } {
  const seeds = [...new Set(experiments.flatMap((e) => e.seeds))].sort((a, b) => a - b);
  return { seeds, repeats: Math.max(1, ...experiments.map((e) => e.repeats)) };
}

/** Query string of a race page; experiments repeat as `e`. */
export function raceQuery(q: { task?: string | null; seed?: number | null; repeat?: number | null; experiments?: string[] }): string {
  const u = new URLSearchParams();
  if (q.task) u.set("task", q.task);
  if (q.seed !== null && q.seed !== undefined) u.set("seed", String(q.seed));
  if (q.repeat) u.set("repeat", String(q.repeat));
  for (const e of q.experiments ?? []) u.append("e", e);
  const s = u.toString();
  return s ? `?${s}` : "";
}

// --- where the harnesses disagree -----------------------------------------------------------------------------

export interface OutcomeLike {
  task_key: string;
  seed: number;
  repeat_index: number;
  status: string;
}

/**
 * For each (task, seed) at one repeat: how many racing experiments succeeded and failed there. A cell with both
 * is contested: watching it shows where one harness design recovers and another does not.
 * @param lanes one episode list per racing experiment
 */
export function outcomeSplits(lanes: OutcomeLike[][], repeat: number): Map<string, { succeeded: number; failed: number }> {
  const out = new Map<string, { succeeded: number; failed: number }>();
  for (const episodes of lanes) {
    for (const e of episodes) {
      if (e.repeat_index !== repeat || (e.status !== "succeeded" && e.status !== "failed")) continue;
      const k = `${e.task_key}:${e.seed}`;
      const c = out.get(k) ?? { succeeded: 0, failed: 0 };
      if (e.status === "succeeded") c.succeeded += 1;
      else c.failed += 1;
      out.set(k, c);
    }
  }
  return out;
}

export const contested = (c: { succeeded: number; failed: number } | undefined) => Boolean(c && c.succeeded && c.failed);

/** The first contested (task, seed) in task, then seed order; else the first task and seed. */
export function firstContested(
  splits: Map<string, { succeeded: number; failed: number }>,
  tasks: string[],
  seeds: number[],
): { task: string | null; seed: number | null } {
  for (const task of tasks) for (const seed of seeds) if (contested(splits.get(`${task}:${seed}`))) return { task, seed };
  return { task: tasks[0] ?? null, seed: seeds[0] ?? null };
}
