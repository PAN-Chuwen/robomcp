// Belief carry-forward: what the agent believes about each object at every step, compared with the truth.
//
// The per-step diff (diff.ts) compares one call's observation with the truth at that same moment. A delayed slip
// passes that check: when the agent places the cube it sees it in the tray, and that observation is correct. The
// cube leaves the tray afterwards, while the agent is no longer looking. So the agent's belief is its *last*
// observation of each object, carried forward until a model sees a newer one, and compared against the truth at
// every later step. The divergence then shows up at the step where the truth changes and the belief does not.
//
// Only observations a model actually read update the belief: executor tool calls, and harness get_scene calls
// whose result went to the planner or the verifier. The harness's final get_scene (read by the eval check, not by
// any model) does not, which is exactly why it exposes the slip.

import { distanceM, observedScene, type SceneObject } from "./diff";
import type { Run } from "./run";

/** A carried-forward belief further than this from the truth is a divergence (a cube is 24 mm; settling is < 5 mm). */
export const BELIEF_TOL_M = 0.01;

export type BeliefSource = "executor" | "planner" | "verifier";

export interface ObjectBelief {
  name: string;
  believed: SceneObject | null; // the agent's last observation of the object; null: never seen
  seenAt: number | null; // env step number of that observation
  truth: SceneObject | null; // null: the object does not exist (the agent saw one that is not there)
  deltaMm: number | null;
  inTrayDiffers: boolean;
  diverged: boolean;
  stale: boolean; // the belief comes from an earlier step than this one
}

export interface BeliefStep {
  step: number;
  seen: BeliefSource | null; // which model read this step's observation, if any
  objects: ObjectBelief[];
  holding: { believed: boolean | null; seenAt: number | null; truth: string | null; differs: boolean };
  diverged: number; // objects diverged + holding mismatch
}

export type DivergenceKind = "left_tray" | "entered_tray" | "moved" | "vanished" | "dropped" | "picked_up";

export interface Divergence {
  stepIndex: number; // index into Run.steps
  step: number; // env step number
  object: string;
  kind: DivergenceKind;
  seenAt: number | null;
  deltaMm: number | null;
}

/** A change a model's read exposed; `before` is what the agent believed until that read. */
export type Revealed = Divergence & { by: BeliefSource; before: SceneObject };

export interface BeliefTrack {
  steps: BeliefStep[];
  /** Where a divergence begins: the object agreed with the belief at the previous step (or this is step 0). */
  onsets: Divergence[];
  /** Divergences still open at the step the eval check scored (the last step when nothing was marked). */
  atScored: Divergence[];
  /**
   * Changes a pure read (get_scene) revealed to a model: the belief just before the read disagreed with the
   * truth it returned. A verifier catching a delayed slip shows up here (and so is not a divergence).
   */
  revealed: Revealed[];
}

/** Which model, if any, read each step's observation (indexed like Run.steps). */
export function seenBy(run: Run): (BeliefSource | null)[] {
  const out: (BeliefSource | null)[] = run.steps.map((s) => (s.by === "executor" ? "executor" : null));
  run.timeline.forEach((item, t) => {
    if (item.event.kind !== "harness_call" || item.stepIndex === null) return;
    // The harness hands a scene to the planner / verifier right after fetching it, before the next robot call.
    for (let u = t + 1; u < run.timeline.length; u++) {
      const e = run.timeline[u].event;
      if (e.kind === "tool" || e.kind === "harness_call") break;
      if (e.kind === "plan" || e.kind === "verify") {
        out[item.stepIndex] = e.kind === "plan" ? "planner" : "verifier";
        break;
      }
    }
  });
  return out;
}

function heldName(h: boolean | string | null | undefined): string | null {
  if (typeof h === "string") return h;
  return h ? "(something)" : null;
}

function kindOf(o: ObjectBelief): DivergenceKind {
  if (!o.truth) return "vanished";
  if (o.believed?.in_tray && !o.truth.in_tray) return "left_tray";
  if (o.believed && !o.believed.in_tray && o.truth.in_tray) return "entered_tray";
  return "moved";
}

export function beliefTrack(run: Run): BeliefTrack {
  const seen = seenBy(run);
  const belief = new Map<string, { obj: SceneObject; at: number }>();
  let holding: { value: boolean; at: number } | null = null;
  const steps: BeliefStep[] = [];
  const onsets: Divergence[] = [];
  const prevDiverged = new Set<string>();

  const revealed: BeliefTrack["revealed"] = [];

  run.steps.forEach((s, i) => {
    const obs = seen[i] ? observedScene(s.observation) : null;
    if (obs && s.tool === "get_scene") {
      for (const o of obs.objects) {
        const b = belief.get(o.name);
        if (!b) continue;
        const d = distanceM(b.obj.position, o.position);
        if (b.obj.in_tray !== o.in_tray || d > BELIEF_TOL_M) {
          const kind: DivergenceKind = b.obj.in_tray && !o.in_tray ? "left_tray" : !b.obj.in_tray && o.in_tray ? "entered_tray" : "moved";
          revealed.push({ stepIndex: i, step: s.step, object: o.name, kind, seenAt: b.at, deltaMm: d * 1000, by: seen[i]!, before: b.obj });
        }
      }
    }
    if (obs) {
      for (const o of obs.objects) belief.set(o.name, { obj: o, at: s.step });
      const h = obs.gripper.holding;
      holding = { value: typeof h === "string" ? true : Boolean(h), at: s.step };
    }

    const names = [...s.truth.objects.map((o) => o.name), ...[...belief.keys()].filter((n) => !s.truth.objects.some((o) => o.name === n))];
    const objects: ObjectBelief[] = names.map((name) => {
      const truth = s.truth.objects.find((o) => o.name === name) ?? null;
      const b = belief.get(name) ?? null;
      if (!b) {
        return { name, believed: null, seenAt: null, truth, deltaMm: null, inTrayDiffers: false, diverged: false, stale: false };
      }
      if (!truth) {
        return { name, believed: b.obj, seenAt: b.at, truth, deltaMm: null, inTrayDiffers: false, diverged: true, stale: b.at < s.step };
      }
      const d = distanceM(b.obj.position, truth.position);
      const inTrayDiffers = b.obj.in_tray !== truth.in_tray;
      return {
        name, believed: b.obj, seenAt: b.at, truth, deltaMm: d * 1000, inTrayDiffers,
        diverged: inTrayDiffers || d > BELIEF_TOL_M, stale: b.at < s.step,
      };
    });

    const trueHeld = heldName(s.truth.gripper.holding);
    const h = holding as { value: boolean; at: number } | null;
    const holdingDiffers = h !== null && h.value !== (trueHeld !== null);
    const hold = { believed: h?.value ?? null, seenAt: h?.at ?? null, truth: trueHeld, differs: holdingDiffers };

    for (const o of objects) {
      if (o.diverged && !prevDiverged.has(o.name)) {
        onsets.push({ stepIndex: i, step: s.step, object: o.name, kind: kindOf(o), seenAt: o.seenAt, deltaMm: o.deltaMm });
      }
    }
    if (holdingDiffers && !prevDiverged.has("(gripper)")) {
      onsets.push({ stepIndex: i, step: s.step, object: trueHeld ?? "gripper", kind: hold.believed ? "dropped" : "picked_up",
        seenAt: hold.seenAt, deltaMm: null });
    }
    prevDiverged.clear();
    objects.filter((o) => o.diverged).forEach((o) => prevDiverged.add(o.name));
    if (holdingDiffers) prevDiverged.add("(gripper)");

    steps.push({ step: s.step, seen: seen[i], objects, holding: hold, diverged: objects.filter((o) => o.diverged).length + (holdingDiffers ? 1 : 0) });
  });

  const scoredIndex = run.scored ? run.steps.findIndex((s) => s.step === run.scored!.after) : run.steps.length - 1;
  const atScored: Divergence[] = [];
  if (scoredIndex >= 0) {
    const open = steps[scoredIndex];
    for (const o of open.objects.filter((x) => x.diverged)) {
      // report the onset of this still-open divergence, so the story starts where it began
      const onset = [...onsets].reverse().find((d) => d.object === o.name && d.stepIndex <= scoredIndex);
      atScored.push(onset ?? { stepIndex: scoredIndex, step: open.step, object: o.name, kind: kindOf(o), seenAt: o.seenAt, deltaMm: o.deltaMm });
    }
  }
  return { steps, onsets, atScored, revealed };
}

/** One sentence for a divergence, e.g. for the "why it failed" callout. */
export function describeDivergence(d: Divergence): string {
  const away = d.deltaMm === null ? "" : `, ${(d.deltaMm / 10).toFixed(1)} cm from where the agent thinks it is`;
  const last = d.seenAt === null ? "The agent never observed it" : `The agent last saw it at step ${d.seenAt}`;
  switch (d.kind) {
    case "left_tray":
      return `${d.object} left the tray after the agent last saw it inside (step ${d.seenAt}); at step ${d.step} it is outside${away}.`;
    case "entered_tray":
      return `${d.object} is in the tray at step ${d.step}, but the agent last saw it outside (step ${d.seenAt}).`;
    case "moved":
      return `${d.object} moved${away}. ${last}.`;
    case "vanished":
      return `The agent believes in ${d.object}, which does not exist at step ${d.step}.`;
    case "dropped":
      return `The gripper is empty at step ${d.step}, but the agent last saw it holding ${d.object === "gripper" ? "something" : d.object} (step ${d.seenAt}).`;
    case "picked_up":
      return `The gripper holds ${d.object} at step ${d.step}, but the agent believes it is empty.`;
  }
}

/** One sentence for a change a read revealed, e.g. "the verifier's read at step 5 showed red_cube had left the tray". */
export function describeReveal(d: Revealed): string {
  const what =
    d.kind === "left_tray" ? `${d.object} had left the tray` :
    d.kind === "entered_tray" ? `${d.object} had landed in the tray` :
    `${d.object} had moved ${((d.deltaMm ?? 0) / 10).toFixed(1)} cm`;
  return `The ${d.by}'s read at step ${d.step} showed ${what} since the agent last saw it (step ${d.seenAt}).`;
}

/** A belief ghost for the 3D view: where the agent thinks an object is, next to where it is. */
export interface BeliefGhost {
  name: string;
  believed: [number, number, number];
  truth: [number, number, number] | null;
  colour: string;
  seenAt: number | null;
  inTray: boolean;
  /** diverged: the agent still believes this; revealed: it believed this until the read at this step. */
  kind: "diverged" | "revealed";
}

/** The ghosts at one step: open divergences, plus what a read at this very step just corrected. */
export function ghostsAt(track: BeliefTrack, run: Run, i: number, colour: (name: string) => string): BeliefGhost[] {
  const b = track.steps[i];
  const step = run.steps[i];
  if (!b || !step) return [];
  const diverged = b.objects
    .filter((o) => o.diverged && o.believed)
    .map((o): BeliefGhost => ({
      name: o.name,
      believed: o.believed!.position,
      truth: o.truth?.position ?? null,
      colour: colour(o.name),
      seenAt: o.seenAt,
      inTray: o.believed!.in_tray,
      kind: "diverged",
    }));
  const revealed = track.revealed
    .filter((d) => d.stepIndex === i)
    .map((d): BeliefGhost => ({
      name: d.object,
      believed: d.before.position,
      truth: step.truth.objects.find((o) => o.name === d.object)?.position ?? null,
      colour: colour(d.object),
      seenAt: d.seenAt,
      inTray: d.before.in_tray,
      kind: "revealed",
    }));
  return diverged.concat(revealed);
}
