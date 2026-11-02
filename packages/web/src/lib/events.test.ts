import { describe, expect, it } from "vitest";
import { describeEvent, plannerAnswer, subtaskSpans } from "./events";
import { joinRun, toTraceEvent } from "./run";

const jsonl = (...records: object[]) => records.map((r) => JSON.stringify(r)).join("\n");
const start = { kind: "start", goal: "订单：把三个方块都装进箱子", mode: "hierarchical", trace_version: 3 };

// The shape of a hierarchical run (from a real kitting-hard trace): a subtask passes, the next one's check finds
// the first cube knocked out, the reflector asks for a replan, the new plan's subtasks pass, the final check passes.
const hierarchical = jsonl(
  start,
  { kind: "plan", plan: { infeasible: [], subtasks: [
    { goal: "把 red_cube 放进箱子", expect: { in_tray: ["red_cube"], not_in_tray: [] } },
    { goal: "把 blue_cube 放进箱子", expect: { in_tray: ["red_cube", "blue_cube"], not_in_tray: [] } },
  ] } },
  { kind: "subtask", goal: "把 red_cube 放进箱子", expect: { in_tray: ["red_cube"], not_in_tray: [] }, attempt: 1 },
  { kind: "say", text: "已成功将 red_cube 放入箱子中。" },
  { kind: "check", goal: "把 red_cube 放进箱子", passed: true, missing: [] },
  { kind: "subtask", goal: "把 blue_cube 放进箱子", expect: { in_tray: ["red_cube", "blue_cube"], not_in_tray: [] }, attempt: 1 },
  { kind: "check", goal: "把 blue_cube 放进箱子", passed: false, missing: ["red_cube 不在箱子里"] },
  { kind: "reflect", verdict: { cause: "other", action: "replan", advice: "需重新规划将red_cube放回托盘", item: "red_cube" }, attempt: 1 },
  { kind: "plan", plan: { infeasible: [{ item: "purple_cube", reason: "不存在" }], subtasks: [
    { goal: "把 red_cube 放进箱子", expect: { in_tray: ["blue_cube", "red_cube"], not_in_tray: [] } },
  ] }, replan: 1 },
  { kind: "subtask", goal: "把 red_cube 放进箱子", expect: { in_tray: ["blue_cube", "red_cube"], not_in_tray: [] }, attempt: 1 },
  { kind: "check", goal: "把 red_cube 放进箱子", passed: false, missing: ["red_cube 不在箱子里"] },
  { kind: "reflect", verdict: { cause: "grasp", action: "retry", advice: "抓取前先张开夹爪" }, attempt: 1 },
  { kind: "subtask", goal: "把 red_cube 放进箱子", expect: { in_tray: ["blue_cube", "red_cube"], not_in_tray: [] }, attempt: 2 },
  { kind: "check", goal: "把 red_cube 放进箱子", passed: true, missing: [] },
  { kind: "check", goal: "最终检查", passed: true, missing: [] },
  { kind: "done", final: "完成子任务：把 red_cube 放进箱子；把 red_cube 放进箱子", tool_calls: 11 },
);

describe("new trace event kinds", () => {
  const run = joinRun(hierarchical, null);
  const kinds = run.timeline.map((t) => t.event.kind);

  it("parses every hierarchical event without warnings or fallbacks", () => {
    expect(run.warnings).toEqual([]);
    expect(kinds).not.toContain("other");
    expect(kinds.filter((k) => k === "subtask")).toHaveLength(4);
  });

  it("shows a hierarchical plan as numbered subtasks with their postconditions", () => {
    const v = describeEvent(run.timeline[1].event);
    expect(v.label).toBe("planner · 2 subtasks");
    expect(v.items[1]).toBe("2. 把 blue_cube 放进箱子  [in tote: red_cube, blue_cube]");
    const re = describeEvent(run.timeline[8].event);
    expect(re.label).toBe("replan 1 · 1 subtask");
    expect(re.chips).toEqual(["infeasible: purple_cube — 不存在"]);
  });

  it("shows checks with what is missing, in English, and the final check apart", () => {
    const failed = describeEvent(run.timeline[6].event);
    expect(failed).toMatchObject({ label: "postcondition check · failed", tone: "fail", items: ["red_cube not in the tote"] });
    const final = describeEvent(run.timeline[14].event);
    expect(final).toMatchObject({ label: "final check · passed", tone: "pass", heading: null });
  });

  it("keeps the reflector's advice as model output, with cause and action as facts", () => {
    const v = describeEvent(run.timeline[7].event);
    expect(v).toMatchObject({ label: "reflector · replan", chips: ["cause: other", "item: red_cube"], model: "需重新规划将red_cube放回托盘" });
  });

  it("maps the fixed final text but keeps the planner's subtask goals", () => {
    expect(run.done?.final).toBe("subtasks done: 把 red_cube 放进箱子; 把 red_cube 放进箱子");
  });

  it("groups events into subtask attempts; a retry keeps its number; each attempt carries its check", () => {
    const spans = subtaskSpans(run.timeline);
    expect(spans[1]).toBeNull(); // the plan
    expect(spans[2]).toMatchObject({ n: 1, attempt: 1, passed: true }); // header
    expect(spans[3]).toBe(spans[2]); // the say inside it
    expect(spans[6]).toMatchObject({ n: 2, passed: false });
    expect(spans[7]?.n).toBe(2); // the reflector's verdict stays with the attempt it judged
    expect(spans[8]).toBeNull(); // the replan closes it
    expect(spans[9]).toMatchObject({ n: 3, attempt: 1, passed: false });
    expect(spans[12]).toMatchObject({ n: 3, attempt: 2, passed: true });
    expect(spans[14]).toBeNull(); // the final check is outside every subtask
  });
});

describe("orchestrator and closed-loop events", () => {
  it("shows a consulted planner's fenced JSON as feasibility, reason and steps", () => {
    const answer = '```json\n{\n  "feasible": false,\n  "reason": "超出工作空间",\n  "steps": []\n}\n```';
    expect(plannerAnswer(answer)).toEqual({ feasible: false, reason: "超出工作空间", steps: [] });
    const v = describeEvent(toTraceEvent({ kind: "think", tool: "consult_planner", question: "为什么 blocked？", answer }));
    expect(v).toMatchObject({ label: "think · consult planner", heading: "为什么 blocked？", headingBy: "asks", chips: ["infeasible"], model: "超出工作空间", body: null });
  });

  it("shows a vision answer as model text", () => {
    const v = describeEvent(toTraceEvent({ kind: "think", tool: "inspect_image", question: "罐子倒了吗？", answer: "没有，罐子是立着的。" }));
    expect(v).toMatchObject({ label: "think · vision model", model: "没有，罐子是立着的。" });
    expect(plannerAnswer("没有，罐子是立着的。")).toBeNull();
  });

  it("shows the verifier's condition when the orchestrator asked for one", () => {
    const v = describeEvent(toTraceEvent({ kind: "verify", verdict: { passed: true, reason: "箱子里只有蓝色方块" }, condition: "箱子里只有橙色罐子和蓝色方块" }));
    expect(v).toMatchObject({ label: "verifier · passed", tone: "pass", heading: "箱子里只有橙色罐子和蓝色方块", model: "箱子里只有蓝色方块" });
    expect(describeEvent(toTraceEvent({ kind: "verify", verdict: { passed: false, reason: "x" } })).heading).toBeNull();
  });

  it("shows a re-observation's changes, or that nothing changed", () => {
    expect(describeEvent(toTraceEvent({ kind: "reobserve", round: 1, changes: [] }))).toMatchObject({ label: "re-observe · round 1", body: "nothing changed: done accepted" });
    expect(describeEvent(toTraceEvent({ kind: "reobserve", round: 2, changes: ["red_cube 离开了箱子"] }))).toMatchObject({ tone: "fail", items: ["red_cube left the tote"] });
    expect(describeEvent(toTraceEvent({ kind: "reobserve", round: 1 })).body).toBe("read the scene again before accepting done");
  });

  it("maps old Chinese tool summaries and keeps the executor's words as model output", () => {
    const tool = describeEvent(toTraceEvent({ kind: "tool", name: "get_scene", args: {}, summary: "场景已读取", step: 3 }));
    expect(tool.body).toBe("get_scene()\n→ scene read");
    expect(describeEvent(toTraceEvent({ kind: "say", text: "已完成。" }))).toMatchObject({ label: "executor says", model: "已完成。", body: null });
  });

  it("shows a flat plan's reason as model output and its steps as facts", () => {
    const v = describeEvent(toTraceEvent({ kind: "plan", plan: { feasible: true, reason: "可以完成", steps: ["pick red_cube", "place_in_tray"] } }));
    expect(v).toMatchObject({ label: "planner · feasible", model: "可以完成", body: "pick red_cube → place_in_tray" });
  });
});

describe("code and dsh events", () => {
  it("shows a program as model output and its result as calls, error and log lines", () => {
    expect(describeEvent(toTraceEvent({ kind: "program", attempt: 1, code: "async def main():\n    pass" }))).toMatchObject({
      label: "program 1", tone: "model", model: "async def main():\n    pass",
    });
    const r = describeEvent(toTraceEvent({
      kind: "program_result", attempt: 2, status: "raised", error: "RuntimeError: cube: blocked",
      calls: ["get_scene() -> scene", "pick('red_cube') -> error blocked"], notes: ["red visible: True"],
    }));
    expect(r).toMatchObject({ label: "program 2 · raised", tone: "fail", body: "RuntimeError: cube: blocked", chips: ["log: red visible: True"] });
    expect(r.items).toHaveLength(2);
  });

  it("shows the todo list with progress, subagents, goal rounds and compaction", () => {
    const todo = describeEvent(toTraceEvent({ kind: "todo", todos: [
      { content: "lift the cup", status: "completed" }, { content: "pack blue", status: "in_progress" },
    ] }));
    expect(todo).toMatchObject({ label: "todo · 1/2 done", items: ["✓ lift the cup", "▸ pack blue"] });
    expect(describeEvent(toTraceEvent({ kind: "delegate", task: "move the box", phase: "end", result: "moved" })))
      .toMatchObject({ label: "subagent · end", heading: "move the box", model: "moved" });
    expect(describeEvent(toTraceEvent({ kind: "goal", phase: "active", round: 2 }))).toMatchObject({
      label: "goal · continuation round 2", tone: "harness",
    });
    expect(describeEvent(toTraceEvent({ kind: "goal", phase: "blocked", round: 1, message: "soap slips" })))
      .toMatchObject({ label: "goal · blocked", tone: "fail", model: "soap slips" });
    expect(describeEvent(toTraceEvent({ kind: "compaction", shrunk: 3, kept: 6 }))).toMatchObject({
      dim: true, body: "shrank 3 old tool results, kept the latest 6 whole",
    });
  });
});

describe("upright postconditions", () => {
  it("shows objects that must stay standing, and parses traces without them", () => {
    const e = toTraceEvent({ kind: "subtask", goal: "move the box, then pack red", attempt: 1,
      expect: { in_tray: ["red_cube"], not_in_tray: [], upright: ["purple_box"] } });
    expect(describeEvent(e).chips).toEqual(["in tote: red_cube", "standing: purple_box"]);
    const old = toTraceEvent({ kind: "subtask", goal: "g", attempt: 1, expect: { in_tray: ["a"], not_in_tray: [] } });
    expect(old.kind === "subtask" && old.expect.upright).toEqual([]);
  });
});

describe("world_model events", () => {
  it("shows the parsed order, each macro with its outcome, and hypotheses about unseen items", () => {
    expect(describeEvent(toTraceEvent({ kind: "order", order: { pack: ["blue_cube"], keep_out: ["red_cube"], upright: [] } })))
      .toMatchObject({ label: "order parsed", chips: ["pack: blue_cube", "keep out: red_cube"] });
    expect(describeEvent(toTraceEvent({ kind: "action", action: "pack", object: "red_cube", error: "blocked", reason: "on the order" })))
      .toMatchObject({ label: "pack · red_cube · blocked", tone: "fail", body: "on the order" });
    expect(describeEvent(toTraceEvent({ kind: "action", action: "clear", object: "purple_box", error: null, reason: null })))
      .toMatchObject({ label: "clear · purple_box", tone: "harness" });
    expect(describeEvent(toTraceEvent({ kind: "hypothesis", item: "blue_cube", covers: ["cyan_cup", "purple_box"] })).body)
      .toBe("could be under: cyan_cup → purple_box");
  });
});
