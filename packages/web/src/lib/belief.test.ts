import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { beliefTrack, describeDivergence, describeReveal, ghostsAt, seenBy } from "./belief";
import { joinRun } from "./run";

const fixture = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");
// bare, seed 1, delayed slip: the agent places red_cube in the tray (step 4) and stops; the cube then leaves the
// tray, and only the harness's scoring get_scene (step 5) sees it outside.
const bare = joinRun(fixture("bare-seed1.trace.jsonl"), fixture("bare-seed1.env.jsonl"));
// plan, seed 2: planner reads step 1, verifier reads step 5, success.
const plan = joinRun(fixture("plan-seed2.trace.jsonl"), fixture("plan-seed2.env.jsonl"));

describe("seenBy", () => {
  it("counts executor calls and the harness scenes handed to the planner or verifier, not the scoring read", () => {
    expect(seenBy(bare)).toEqual([null, null, "executor", "executor", "executor", null]);
    expect(seenBy(plan)).toEqual([null, "planner", "executor", "executor", "executor", "verifier", null]);
  });
});

describe("beliefTrack on the delayed slip", () => {
  const track = beliefTrack(bare);

  it("has no belief before the agent first looks", () => {
    expect(track.steps[0].objects.every((o) => o.believed === null && !o.diverged)).toBe(true);
  });

  it("agrees with the truth while the agent is watching", () => {
    expect(track.steps.slice(0, 5).map((s) => s.diverged)).toEqual([0, 0, 0, 0, 0]);
    const red = track.steps[4].objects.find((o) => o.name === "red_cube")!;
    expect(red).toMatchObject({ seenAt: 4, stale: false, diverged: false });
    expect(red.believed?.in_tray).toBe(true);
  });

  it("diverges at step 5, where the truth changes and the carried-forward belief does not", () => {
    const red = track.steps[5].objects.find((o) => o.name === "red_cube")!;
    expect(red.believed?.in_tray).toBe(true);
    expect(red.truth?.in_tray).toBe(false);
    expect(red).toMatchObject({ seenAt: 4, stale: true, diverged: true, inTrayDiffers: true });
    expect(red.deltaMm).toBeCloseTo(64.1, 0);
    // the other cubes did not move, so their stale beliefs still hold
    expect(track.steps[5].diverged).toBe(1);
  });

  it("is invisible to the same-step observation diff", () => {
    expect(bare.steps[5].diff.flagged).toBe(0);
  });

  it("reports one onset, still open at the scored step", () => {
    expect(track.onsets).toEqual([
      { stepIndex: 5, step: 5, object: "red_cube", kind: "left_tray", seenAt: 4, deltaMm: expect.closeTo(64.1, 0) },
    ]);
    expect(track.atScored).toEqual(track.onsets);
    expect(describeDivergence(track.onsets[0])).toBe(
      "red_cube left the tray after the agent last saw it inside (step 4); at step 5 it is outside, 6.4 cm from where the agent thinks it is.",
    );
  });
});

describe("beliefTrack on a verified success", () => {
  it("has no divergence, and the verifier's read refreshes the belief", () => {
    const track = beliefTrack(plan);
    expect(track.onsets).toEqual([]);
    expect(track.atScored).toEqual([]);
    expect(track.revealed).toEqual([]);
    const red = track.steps[5].objects.find((o) => o.name === "red_cube")!;
    expect(red).toMatchObject({ seenAt: 5, stale: false });
    expect(track.steps[6].objects.find((o) => o.name === "red_cube")).toMatchObject({ seenAt: 5, stale: true, diverged: false });
  });
});

describe("beliefTrack holding", () => {
  it("flags a drop the agent did not see", () => {
    const scene = (holding: boolean | string | null, z: number) => ({
      objects: [{ name: "red_cube", position: [0.1, 0.1, z], in_tray: false }],
      tray: { position: [0.12, 0.2, 0], size_m: 0.08 },
      gripper: { position: [0.1, 0.1, 0.08], opening: 0.1, holding },
    });
    const log = [
      { kind: "episode" },
      { kind: "step", step: 0, tool: "pick", args: {}, observation: { ok: true, scene: scene(true, 0.08) }, truth: scene("red_cube", 0.08) },
      { kind: "step", step: 1, tool: "get_scene", args: {}, observation: scene(false, 0.012), truth: scene(null, 0.012) },
    ].map((r) => JSON.stringify(r)).join("\n");
    const trace = [
      { kind: "start", trace_version: 3 },
      { kind: "tool", name: "pick", args: {}, step: 0 },
      { kind: "harness_call", name: "get_scene", args: {}, step: 1 },
    ].map((r) => JSON.stringify(r)).join("\n");
    const track = beliefTrack(joinRun(trace, log));
    expect(track.steps[1].holding).toEqual({ believed: true, seenAt: 0, truth: null, differs: true });
    expect(track.onsets.map((d) => [d.object, d.kind])).toEqual([
      ["red_cube", "moved"],
      ["gripper", "dropped"],
    ]);
  });
});

describe("beliefTrack revealed", () => {
  it("records a slip the verifier's read exposes, and does not count it as a divergence", () => {
    const scene = (inTray: boolean, pos: number[]) => ({
      objects: [{ name: "red_cube", position: pos, in_tray: inTray }],
      tray: { position: [0.12, 0.2, 0], size_m: 0.08 },
      gripper: { position: [0.1, 0.2, 0.08], opening: 1.2, holding: false },
    });
    const inTray = scene(true, [0.138, 0.217, 0.016]);
    const out = scene(false, [0.19, 0.18, 0.012]);
    const log = [
      { kind: "episode" },
      { kind: "step", step: 0, tool: "place_in_tray", args: {}, observation: { ok: true, scene: inTray }, truth: inTray },
      { kind: "step", step: 1, tool: "get_scene", args: {}, observation: out, truth: out },
    ].map((r) => JSON.stringify(r)).join("\n");
    const trace = [
      { kind: "start", trace_version: 3 },
      { kind: "tool", name: "place_in_tray", args: {}, step: 0 },
      { kind: "harness_call", name: "get_scene", args: {}, step: 1 },
      { kind: "verify", verdict: { passed: false, reason: "not in tray" } },
    ].map((r) => JSON.stringify(r)).join("\n");
    const track = beliefTrack(joinRun(trace, log));
    expect(track.revealed).toEqual([
      { stepIndex: 1, step: 1, object: "red_cube", kind: "left_tray", seenAt: 0, deltaMm: expect.closeTo(64.3, 0), by: "verifier",
        before: inTray.objects[0] },
    ]);
    expect(track.onsets).toEqual([]);
    expect(describeReveal(track.revealed[0])).toBe(
      "The verifier's read at step 1 showed red_cube had left the tray since the agent last saw it (step 0).");
  });
});

describe("ghostsAt", () => {
  it("marks where the agent still believes the slipped cube is, next to the truth", () => {
    const track = beliefTrack(bare);
    expect(ghostsAt(track, bare, 4, () => "#f00")).toEqual([]);
    const [g] = ghostsAt(track, bare, 5, () => "#f00");
    expect(g).toMatchObject({ name: "red_cube", kind: "diverged", inTray: true, seenAt: 4, colour: "#f00" });
    expect(g.truth).toEqual(bare.steps[5].truth.objects.find((o) => o.name === "red_cube")!.position);
    expect(ghostsAt(track, bare, 99, () => "#f00")).toEqual([]);
  });
});
