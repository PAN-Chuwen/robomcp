import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { poseTrackFromLog } from "./poses";
import { argsText, contested, firstContested, laneAt, outcomeSplits, pickRaceExperiments, raceDuration, raceLane, raceQuery, raceSpace, stepCode } from "./race";
import { joinRun } from "./run";
import { STEP_S_WITHOUT_POSES } from "./timeline";

const fixture = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");
// bare, seed 1, delayed slip, no poses; plan, seed 2, with poses
const bare = joinRun(fixture("bare-seed1.trace.jsonl"), fixture("bare-seed1.env.jsonl"));
const planLog = fixture("plan-seed2.env.jsonl");
const plan = joinRun(fixture("plan-seed2.trace.jsonl"), planLog);
const planPoses = poseTrackFromLog(planLog, plan.steps.map((s) => s.step), 8)!;

describe("raceLane", () => {
  it("labels every step and counts executor calls as they happen", () => {
    const lane = raceLane(bare, null);
    expect(lane.steps.map((s) => s.tool)).toEqual(["reset_scene", "get_scene", "get_scene", "pick", "place_in_tray", "get_scene"]);
    expect(lane.steps.map((s) => s.toolCalls)).toEqual([0, 0, 1, 2, 3, 3]);
    expect(lane.steps[3]).toMatchObject({ by: "executor", ok: true, code: null, args: "object_name: red_cube" });
    expect(lane.end).toBeCloseTo(6 * STEP_S_WITHOUT_POSES);
    expect(lane.box).not.toBeNull();
  });

  it("carries the belief ghost of the delayed slip onto the step where the truth changes", () => {
    const lane = raceLane(bare, null);
    expect(lane.steps[4].ghosts).toEqual([]);
    expect(lane.steps[5].ghosts.map((g) => [g.name, g.kind])).toEqual([["red_cube", "diverged"]]);
  });

  it("times steps on the pose clock when the episode has poses", () => {
    const lane = raceLane(plan, planPoses);
    expect(lane.ends).toHaveLength(plan.steps.length);
    expect(lane.end).toBe(planPoses.clock[planPoses.stepEnd.at(-1)!]);
    expect(lane.end).toBeGreaterThan(5); // pick + place take seconds of simulated time
  });
});

describe("the shared clock", () => {
  const short = { ends: [1, 2], end: 2 };
  const long = { ends: [1, 4, 9], end: 9 };

  it("runs until the longest lane is done; a finished lane holds its last step", () => {
    expect(raceDuration([short, long, null])).toBe(9);
    expect(laneAt(short, 0.5)).toEqual({ index: 0, finished: false });
    expect(laneAt(short, 5)).toEqual({ index: 1, finished: true });
    expect(laneAt(long, 5)).toEqual({ index: 2, finished: false });
    expect(laneAt({ ends: [], end: 0 }, 1)).toEqual({ index: -1, finished: true });
  });
});

describe("step labels", () => {
  it("shortens arguments and names failure codes", () => {
    expect(argsText({})).toBe("");
    expect(argsText({ x: 0.2, y: -0.1, z: 0.05 })).toBe("x: 0.2, y: -0.1, z: 0.05");
    expect(argsText({ object_name: "a_really_long_object_name_for_this_scene" }, 20)).toBe("object_name: a_real…");
    expect(stepCode({ ok: false, error: "unreachable" }, false, false)).toBe("unreachable");
    expect(stepCode({ ok: false }, false, false)).toBe("failed");
    expect(stepCode({ ok: false, blocked: true }, false, true)).toBe("blocked");
    expect(stepCode({ ok: true }, true, false)).toBeNull();
  });
});

describe("pickRaceExperiments", () => {
  const exps = [
    { id: "e4", agent_version_id: "bare" },
    { id: "e3", agent_version_id: "plan" },
    { id: "e2", agent_version_id: "bare" }, // an older rerun of bare
    { id: "e1", agent_version_id: "verify" },
    { id: "e0", agent_version_id: "reobserve" },
    { id: "ex", agent_version_id: "guided" },
  ];

  it("defaults to the newest run of each harness, four at most", () => {
    expect(pickRaceExperiments(exps, []).map((e) => e.id)).toEqual(["e4", "e3", "e1", "e0"]);
  });

  it("keeps the requested ones in order, dropping unknown and repeated ids", () => {
    expect(pickRaceExperiments(exps, ["e2", "nope", "e4", "e2"]).map((e) => e.id)).toEqual(["e2", "e4"]);
    expect(pickRaceExperiments(exps, ["nope"]).map((e) => e.id)).toHaveLength(4);
  });

  it("offers the union of seeds and the largest repeat count", () => {
    expect(raceSpace([{ seeds: [3, 1], repeats: 1 }, { seeds: [2, 1], repeats: 2 }])).toEqual({ seeds: [1, 2, 3], repeats: 2 });
    expect(raceSpace([])).toEqual({ seeds: [], repeats: 1 });
  });

  it("writes the query with one e per experiment", () => {
    expect(raceQuery({ task: "red", seed: 2, repeat: 0, experiments: ["a", "b"] })).toBe("?task=red&seed=2&e=a&e=b");
    expect(raceQuery({})).toBe("");
  });
});

describe("where the harnesses disagree", () => {
  const ep = (task_key: string, seed: number, status: string, repeat_index = 0) => ({ task_key, seed, repeat_index, status });
  const lanes = [
    [ep("red", 1, "succeeded"), ep("red", 2, "succeeded"), ep("all", 1, "succeeded"), ep("red", 1, "failed", 1)],
    [ep("red", 1, "succeeded"), ep("red", 2, "failed"), ep("all", 1, "error")],
  ];

  it("counts outcomes per (task, seed) at one repeat, ignoring unscored episodes", () => {
    const s = outcomeSplits(lanes, 0);
    expect(s.get("red:2")).toEqual({ succeeded: 1, failed: 1 });
    expect(s.get("all:1")).toEqual({ succeeded: 1, failed: 0 });
    expect(contested(s.get("red:2"))).toBe(true);
    expect(contested(s.get("red:1"))).toBe(false);
    expect(contested(undefined)).toBe(false);
  });

  it("opens on the first contested cell, else the first task and seed", () => {
    expect(firstContested(outcomeSplits(lanes, 0), ["all", "red"], [1, 2])).toEqual({ task: "red", seed: 2 });
    expect(firstContested(outcomeSplits(lanes, 1), ["all", "red"], [1, 2])).toEqual({ task: "all", seed: 1 });
    expect(firstContested(new Map(), [], [])).toEqual({ task: null, seed: null });
  });
});
