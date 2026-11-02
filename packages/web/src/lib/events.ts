// How the episode page's agent timeline shows each trace event: a header, the harness's facts (mono), the model's
// own words (marked as model output, shown as written), lists and chips. Plus the hierarchical harness's structure:
// which events belong to which subtask, and how each subtask attempt's postcondition check came out.

import type { Expect, TimelineItem, TraceEvent } from "./run";

export type Tone = "model" | "tool" | "harness" | "say" | "pass" | "fail" | "think" | "muted";

export interface EventView {
  label: string;
  tone: Tone;
  /** A line in bold above the rest (a subtask's goal, a verifier's condition, a think tool's question). */
  heading: string | null;
  /** Whose words the heading is, when a model wrote it: "goal" (planner), "asks" (executor), "condition" (executor). */
  headingBy: string | null;
  /** Harness facts: tool calls, summaries, counts (monospace). */
  body: string | null;
  /** What a model wrote (executor, planner, verifier, reflector, vision model): shown as is, labelled model output. */
  model: string | null;
  items: string[];
  chips: string[];
  /** Shown dimmed and small (harness bookkeeping calls). */
  dim: boolean;
}

const json = (v: unknown) => JSON.stringify(v);
const call = (name: string, args: Record<string, unknown>) => `${name}(${Object.keys(args).length ? json(args) : ""})`;

/** "in tote: a, b · not in tote: c" chips of a subtask's postcondition. */
export function expectChips(e: Expect): string[] {
  const out: string[] = [];
  if (e.in_tray.length) out.push(`in tote: ${e.in_tray.join(", ")}`);
  if (e.not_in_tray.length) out.push(`not in tote: ${e.not_in_tray.join(", ")}`);
  if (e.upright.length) out.push(`standing: ${e.upright.join(", ")}`);
  return out;
}

/**
 * A planner's answer as the orchestrator received it: usually a fenced JSON plan {feasible, reason, steps}. Parsed
 * when it is one, so the timeline shows "feasible" + the reason + the steps instead of raw JSON.
 */
export function plannerAnswer(text: string): { feasible: boolean | null; reason: string | null; steps: string[] } | null {
  const m = /```(?:json)?\s*([\s\S]*?)```/.exec(text);
  try {
    const v: unknown = JSON.parse((m ? m[1] : text).trim());
    if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
    const o = v as Record<string, unknown>;
    if (!("feasible" in o) && !("steps" in o) && !("reason" in o)) return null;
    return {
      feasible: typeof o.feasible === "boolean" ? o.feasible : null,
      reason: typeof o.reason === "string" ? o.reason : null,
      steps: Array.isArray(o.steps) ? o.steps.map((s) => (typeof s === "string" ? s : json(s))) : [],
    };
  } catch {
    return null;
  }
}

const THINK_TOOLS: Record<string, string> = {
  consult_planner: "think · consult planner",
  inspect_image: "think · vision model",
};

export function describeEvent(e: TraceEvent): EventView {
  const v: EventView = { label: "", tone: "muted", heading: null, headingBy: null, body: null, model: null, items: [], chips: [], dim: false };
  switch (e.kind) {
    case "start":
      v.label = "start";
      v.body = e.goal;
      break;
    case "plan": {
      const p = e.plan;
      v.tone = "model";
      if (p.subtasks) {
        v.label = `${e.replan ? `replan ${e.replan}` : "planner"} · ${p.subtasks.length} subtask${p.subtasks.length === 1 ? "" : "s"}`;
        v.items = p.subtasks.map((t, i) => `${i + 1}. ${t.goal}${expectChips(t.expect).length ? `  [${expectChips(t.expect).join(" · ")}]` : ""}`);
        v.chips = (p.infeasible ?? []).map((x) => `infeasible: ${x.item}${x.reason ? ` — ${x.reason}` : ""}`);
      } else {
        v.label = `planner · ${p.feasible === false ? "infeasible" : "feasible"}`;
        v.model = p.reason || null;
        v.body = p.steps?.length ? p.steps.join(" → ") : null;
      }
      break;
    }
    case "subtask":
      v.label = `subtask${e.attempt > 1 ? ` · attempt ${e.attempt}` : ""}`;
      v.tone = "model";
      v.heading = e.goal;
      v.headingBy = "goal";
      v.chips = expectChips(e.expect);
      break;
    case "check":
      v.label = `${e.goal === "final check" ? "final check" : "postcondition check"} · ${e.passed ? "passed" : "failed"}`;
      v.tone = e.passed ? "pass" : "fail";
      v.heading = e.goal === "final check" ? null : e.goal;
      v.items = e.missing;
      v.body = e.passed ? "all expected conditions hold in the observation" : null;
      break;
    case "reflect": {
      const r = e.verdict;
      v.label = `reflector · ${r.action ?? "?"}`;
      v.tone = r.action === "infeasible" ? "fail" : "think";
      v.chips = [r.cause && `cause: ${r.cause}`, r.item && `item: ${r.item}`].filter((x): x is string => !!x);
      v.model = r.advice || null;
      break;
    }
    case "think": {
      v.label = THINK_TOOLS[e.tool] ?? `think · ${e.tool}`;
      v.tone = "think";
      v.heading = e.question || null;
      v.headingBy = "asks";
      const plan = e.tool === "consult_planner" ? plannerAnswer(e.answer) : null;
      if (plan) {
        if (plan.feasible !== null) v.chips = [plan.feasible ? "feasible" : "infeasible"];
        v.model = plan.reason;
        v.body = plan.steps.length ? plan.steps.join(" → ") : null;
      } else {
        v.model = e.answer || null;
      }
      break;
    }
    case "reobserve":
      v.label = `re-observe${e.round !== null ? ` · round ${e.round}` : ""}`;
      v.tone = e.changes?.length ? "fail" : "harness";
      if (e.changes === null) v.body = "read the scene again before accepting done";
      else if (e.changes.length === 0) v.body = "nothing changed: done accepted";
      else v.items = e.changes;
      break;
    case "order":
      v.label = "order parsed";
      v.tone = "model";
      v.chips = [
        e.pack.length ? `pack: ${e.pack.join(", ")}` : null,
        e.keep_out.length ? `keep out: ${e.keep_out.join(", ")}` : null,
        e.upright.length ? `standing: ${e.upright.join(", ")}` : null,
      ].filter((x): x is string => !!x);
      break;
    case "action":
      v.label = `${e.action}${e.object ? ` · ${e.object}` : ""}${e.error ? ` · ${e.error}` : ""}`;
      v.tone = e.error ? "fail" : e.action === "report" ? "think" : "harness";
      v.body = e.reason;
      break;
    case "hypothesis":
      v.label = `hypothesis · ${e.item} unseen`;
      v.tone = "think";
      v.body = e.covers.length ? `could be under: ${e.covers.join(" → ")}` : "nothing seen could hide it";
      break;
    case "program":
      v.label = `program ${e.attempt}`;
      v.tone = "model";
      v.model = e.code ?? "(no code block in the reply)";
      break;
    case "program_result":
      v.label = `program ${e.attempt} · ${e.status === "finished" ? "finished" : "raised"}`;
      v.tone = e.status === "finished" ? "harness" : "fail";
      v.items = e.calls;
      v.body = e.error;
      v.chips = e.notes.map((n) => `log: ${n}`);
      break;
    case "todo": {
      const mark: Record<string, string> = { completed: "✓", in_progress: "▸", pending: "○" };
      v.label = `todo · ${e.todos.filter((t) => t.status === "completed").length}/${e.todos.length} done`;
      v.tone = "model";
      v.items = e.todos.map((t) => `${mark[t.status] ?? "○"} ${t.content}`);
      break;
    }
    case "delegate":
      v.label = `subagent · ${e.phase}`;
      v.tone = "think";
      v.heading = e.task || null;
      v.headingBy = e.phase === "start" ? "asks" : null;
      v.model = e.result;
      break;
    case "goal":
      v.label = e.phase === "active" ? `goal · continuation round ${e.round ?? "?"}` : `goal · ${e.phase}`;
      v.tone = e.phase === "complete" ? "pass" : e.phase === "blocked" ? "fail" : "harness";
      v.body = e.phase === "active" ? "the model stopped without marking the goal: sent back to work" : null;
      v.model = e.message;
      break;
    case "compaction":
      v.label = "compaction";
      v.tone = "harness";
      v.dim = true;
      v.body = `shrank ${e.shrunk} old tool result${e.shrunk === 1 ? "" : "s"}, kept the latest ${e.kept ?? "?"} whole`;
      break;
    case "tool":
      v.label = "executor";
      v.tone = "tool";
      v.body = `${call(e.name, e.args)}${e.summary ? `\n→ ${e.summary}` : ""}`;
      break;
    case "harness_call":
      v.label = "harness";
      v.tone = "harness";
      v.dim = true;
      v.body = call(e.name, e.args);
      break;
    case "say":
      v.label = "executor says";
      v.tone = "say";
      v.model = e.text;
      break;
    case "verify":
      v.label = `verifier · ${e.verdict.passed ? "passed" : "failed"}`;
      v.tone = e.verdict.passed ? "pass" : "fail";
      v.heading = e.condition;
      v.headingBy = e.condition ? "condition" : null;
      v.model = e.verdict.reason || null;
      break;
    case "scored_steps":
      v.label = "eval check";
      v.body = `compares step ${e.before} (before) with step ${e.after} (after)`;
      break;
    case "done":
      v.label = "done";
      v.body = `${e.tool_calls ?? "?"} tool calls · ${e.model_calls ?? "?"} model calls · ${e.seconds ?? "?"} s · ${e.prompt_tokens ?? "?"} prompt tokens`;
      break;
    case "other":
      v.label = e.original_kind;
      v.body = json(e.data);
      break;
  }
  return v;
}

export interface SubtaskSpan {
  /** 1-based subtask number in the order the harness started them (retries count as the same subtask). */
  n: number;
  attempt: number;
  /** The postcondition check that closed this attempt: passed, failed, or null while none came. */
  passed: boolean | null;
}

/**
 * For each timeline item, the subtask attempt it belongs to (null outside any). An attempt opens at a `subtask`
 * event and takes everything up to the next subtask, plan, final check, scored_steps or done; its check and the
 * reflector's verdict on it stay inside. A retry of the same goal keeps its number.
 */
export function subtaskSpans(timeline: TimelineItem[]): (SubtaskSpan | null)[] {
  const out: (SubtaskSpan | null)[] = [];
  let open: SubtaskSpan | null = null;
  let n = 0;
  let lastGoal: string | null = null;
  for (const { event: e } of timeline) {
    if (e.kind === "subtask") {
      if (!(e.attempt > 1 && e.goal === lastGoal)) n += 1;
      lastGoal = e.goal;
      open = { n, attempt: e.attempt, passed: null };
    } else if (e.kind === "plan" || e.kind === "scored_steps" || e.kind === "done" || (e.kind === "check" && e.goal === "final check")) {
      open = null;
    }
    if (e.kind === "check" && open && open.passed === null) open.passed = e.passed;
    out.push(open);
  }
  return out;
}
