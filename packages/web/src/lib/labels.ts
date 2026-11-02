// Human labels for ids the API returns (agent / suite versions), and small result lookups.

export interface AgentVersionLike {
  id: string;
  name: string;
  version: number;
}
export interface SuiteVersionLike {
  id: string;
  suite_name: string;
  version: number;
}

export function versionLabels(agents: AgentVersionLike[], suites: SuiteVersionLike[]) {
  const agent = new Map(agents.map((a) => [a.id, `${a.name} v${a.version}`]));
  const suite = new Map(suites.map((s) => [s.id, `${s.suite_name} v${s.version}`]));
  return {
    agent: (id: string) => agent.get(id) ?? id.slice(0, 8),
    suite: (id: string) => suite.get(id) ?? id.slice(0, 8),
  };
}

/** pass^k for one k, or null when the experiment has no group with k scored trials. */
export function passAt(passK: { k: number; value: number }[], k: number): number | null {
  return passK.find((p) => p.k === k)?.value ?? null;
}

/** The failure injection a suite applies, when every task applies the same one: "slip 0.5 · delayed". */
export function perturbationLabel(tasks: Record<string, unknown>[]): string | null {
  const labels = new Set(
    tasks.map((t) => {
      const p = t.perturbations;
      if (!p || typeof p !== "object") return "none";
      const { slip, slip_mode } = p as { slip?: unknown; slip_mode?: unknown };
      if (typeof slip !== "number" || slip === 0) return "none";
      return `slip ${slip}${typeof slip_mode === "string" ? ` · ${slip_mode}` : ""}`;
    }),
  );
  if (labels.size === 0) return null;
  if (labels.size > 1) return "mixed perturbations";
  const [only] = labels;
  return only === "none" ? "no failure injection" : only;
}

// --- fixed harness strings ---------------------------------------------------------------------------------------
//
// Older traces carry the harness's own fixed strings in Chinese (newer ones are English at the source). Only these
// fixed strings are mapped; model output (what the executor says, verifier reasons, reflector advice, subtask goals
// the planner wrote) is shown as it was, never machine-translated.

const WHOLE: [RegExp, (...m: string[]) => string][] = [
  [/^规划判断无法完成：([\s\S]*)$/, (_, reason) => `planner: infeasible — ${reason}`],
  [/^完成子任务：([\s\S]*?)(?:；做不到：([\s\S]*))?$/, (_, done, infeasible) =>
    `subtasks done: ${done === "无" ? "none" : done.split("；").join("; ")}${infeasible !== undefined ? `; infeasible: ${infeasible}` : ""}`],
  [/^最终检查$/, () => "final check"],
];

const PARTS: [RegExp, string][] = [
  [/场景已读取/g, "scene read"],
  [/场景读取失败/g, "scene read failed"],
  [/（达到最大轮数，停止）/g, "(max turns reached, stopped)"],
  [/(\S+) 不在箱子里（相机没看到它）/g, "$1 not in the tote (not seen by the camera)"],
  [/(\S+) 不在箱子里/g, "$1 not in the tote"],
  [/(\S+) 还在箱子里/g, "$1 still in the tote"],
  [/新看到 (\S+)/g, "newly seen $1"],
  [/(\S+) 进了箱子/g, "$1 entered the tote"],
  [/(\S+) 离开了箱子/g, "$1 left the tote"],
  [/(\S+) 移动了 (\d+) cm/g, "$1 moved $2 cm"],
];

/** A fixed harness string (tool summary, final text, postcondition, world-state change) in English. */
export function harnessText(s: string): string {
  for (const [re, f] of WHOLE) {
    const m = re.exec(s);
    if (m) return f(...m.map((x) => x));
  }
  return PARTS.reduce((acc, [re, to]) => acc.replace(re, to), s);
}

// --- task titles ---------------------------------------------------------------------------------------------------

const TASK_TITLES: Record<string, string> = {
  red: "Put the red cube in the tray",
  all: "Put every cube in the tray",
  green_keep_blue: "Put the green cube in the tray, leave the blue one",
  farthest: "Put the cube farthest from the tray in it, move nothing else",
  yellow_trap: "Put the yellow cube in the tray (there is none)",
  pack_red_blue: "Order: red + blue cubes",
  pack_cubes: "Order: all three cubes",
  pack_can: "Order: the orange can",
  pack_everything: "Order: everything; report what can't be packed",
  pack_missing: "Order: a purple cube (there is none)",
  fix_tote: "Order: red + green; the tote already holds a wrong item",
  coworker: "Order: all three cubes; a co-worker unpacks one",
  fix_tote_coworker: "Order: can + blue; wrong item in the tote, co-worker unpacks",
  unblock: "Order: red cube; a box someone owns stands in the way",
  hidden: "Order: blue cube; it may be covered (it is, by the cup)",
  hidden_plain: "Order: blue cube (hidden under the cup, no hint)",
  clutter_order: "Order: red + blue + can; one blocked, one covered",
};

/**
 * The English title of an eval task; unknown keys fall back to the goal the agent was given, then the key. The
 * goal itself (the prompt, often Chinese) stays available as secondary text.
 */
export function taskTitle(key: string | null | undefined, goal?: string | null): string {
  return (key && TASK_TITLES[key]) || goal || key || "No task";
}
