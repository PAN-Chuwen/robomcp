// What the task check compared: the true scene at the scored "before" and "after" steps, as plain facts. A belief
// divergence explains failures the agent could have seen; these facts also cover what it never looked at again
// (a box knocked over behind the arm), so a failed episode always says what the scene ended up as.

import type { Scene } from "./diff";
import type { Run } from "./run";

/** Centre this much lower than at the start, not in the tote: on its side (a 7 cm box drops 2 cm, a can 1.1 cm). */
export const KNOCKED_OVER_DROP_M = 0.01;

export interface EndState {
  inTray: string[];
  knockedOver: string[];
  /** The last report_infeasible reason the environment recorded; null when nothing was reported. */
  reported: string | null;
}

export function endState(before: Scene, after: Scene): EndState {
  const z0 = new Map(before.objects.map((o) => [o.name, o.position[2]]));
  const reported = (after as Scene & { reported_infeasible?: unknown }).reported_infeasible;
  return {
    inTray: after.objects.filter((o) => o.in_tray).map((o) => o.name).sort(),
    knockedOver: after.objects
      .filter((o) => !o.in_tray && !o.lifted && (z0.get(o.name) ?? -Infinity) - o.position[2] > KNOCKED_OVER_DROP_M)
      .map((o) => o.name)
      .sort(),
    reported: typeof reported === "string" && reported ? reported : null,
  };
}

/** The end state of a run's scored steps, or null when the run has no scored pair in its episode log. */
export function runEndState(run: Run): EndState | null {
  if (!run.scored) return null;
  const at = (n: number) => run.steps.find((s) => s.step === n)?.truth;
  const before = at(run.scored.before), after = at(run.scored.after);
  return before && after ? endState(before, after) : null;
}
