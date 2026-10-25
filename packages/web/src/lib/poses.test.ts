import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { joinRun } from "./run";
import { conjugate, frameAt, stepEndMask, POSE_STRIDE, poseTrackFromLog, rotate, samplePose, STEP_GAP_S, stepAt, tcpOffset } from "./poses";

const fixture = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");
// plan, seed 2, with poses at 25 Hz: reset (14 frames), get_scene ×2 (1 each), pick (120), place (118), get_scene ×2.
const LOG = fixture("plan-seed2.env.jsonl");
const run = joinRun(fixture("plan-seed2.trace.jsonl"), LOG);
const stepNumbers = run.steps.map((s) => s.step);

describe("poseTrackFromLog", () => {
  const track = poseTrackFromLog(LOG, stepNumbers)!;

  it("reads the posed bodies from the header", () => {
    expect(track.bodies).toHaveLength(12);
    expect(track.bodies.slice(-4)).toEqual(["red_cube", "green_cube", "blue_cube", "tray"]);
  });

  it("downsamples to at most 12.5 Hz but keeps the last frame of every step", () => {
    const full = poseTrackFromLog(LOG, stepNumbers, 1000)!;
    expect(full.times).toHaveLength(14 + 1 + 1 + 120 + 118 + 1 + 1);
    expect(track.times.length).toBeLessThan(full.times.length * 0.6);
    for (let i = 1; i < track.times.length; i++) {
      const sameStep = track.stepEnd.some((e, s) => i > track.stepStart[s] && i <= e);
      if (sameStep && !track.stepEnd.includes(i)) expect(track.times[i] - track.times[i - 1]).toBeGreaterThanOrEqual(0.079);
    }
    // the last frame of each step matches the unsampled track
    track.stepEnd.forEach((e, s) => {
      const fe = full.stepEnd[s];
      expect(track.times[e]).toBe(full.times[fe]);
      expect(track.data.slice(e * 12 * POSE_STRIDE, (e + 1) * 12 * POSE_STRIDE)).toEqual(
        full.data.slice(fe * 12 * POSE_STRIDE, (fe + 1) * 12 * POSE_STRIDE));
    });
  });

  it("aligns step ranges with the replay's steps; instant calls get one frame", () => {
    expect(track.stepStart).toHaveLength(run.steps.length);
    expect(track.stepStart[1]).toBe(track.stepEnd[1]); // get_scene
    expect(track.stepEnd[3] - track.stepStart[3]).toBeGreaterThan(30); // pick
    for (let s = 1; s < track.stepEnd.length; s++) expect(track.stepStart[s]).toBe(track.stepEnd[s - 1] + 1);
  });

  it("puts a visible pause on every step boundary of the playback clock", () => {
    for (let i = 1; i < track.clock.length; i++) expect(track.clock[i]).toBeGreaterThanOrEqual(track.clock[i - 1]);
    const s = 2; // get_scene right after get_scene: zero sim time, one gap of clock time
    expect(track.clock[track.stepEnd[s]] - track.clock[track.stepEnd[s - 1]]).toBeCloseTo(STEP_GAP_S, 3);
  });

  it("matches the episode log's truth at the end of each step (red cube position)", () => {
    const red = track.bodies.indexOf("red_cube");
    const out = new Float64Array(7);
    run.steps.forEach((step, s) => {
      samplePose(track, track.stepEnd[s], 0, red, out);
      const truth = step.truth.objects.find((o) => o.name === "red_cube")!.position;
      expect(Math.hypot(out[0] - truth[0], out[1] - truth[1], out[2] - truth[2])).toBeLessThan(0.002);
    });
  });

  it("returns null for logs recorded before poses existed", () => {
    expect(poseTrackFromLog(fixture("bare-seed1.env.jsonl"), [0, 1, 2, 3, 4, 5])).toBeNull();
  });
});

describe("frameAt / stepAt", () => {
  const clock = [0, 1, 1, 3];
  it("finds the interval and the blend, clamped at both ends", () => {
    expect(frameAt(clock, -1)).toEqual({ i: 0, alpha: 0 });
    expect(frameAt(clock, 0.25)).toEqual({ i: 0, alpha: 0.25 });
    expect(frameAt(clock, 2)).toEqual({ i: 2, alpha: 0.5 });
    expect(frameAt(clock, 9)).toEqual({ i: 3, alpha: 0 });
    expect(frameAt([], 1).i).toBe(-1);
  });

  it("holds the last pose of a step through the gap instead of blending into the next step", () => {
    const track = { scene: "tabletop", bodies: [], times: [0, 1, 1], clock: [0, 1, 2], data: [], stepStart: [0, 2], stepEnd: [1, 2] };
    const hold = stepEndMask(track);
    expect([...hold]).toEqual([0, 1, 1]);
    expect(frameAt(track.clock, 0.5, hold)).toEqual({ i: 0, alpha: 0.5 });
    expect(frameAt(track.clock, 1.5, hold)).toEqual({ i: 1, alpha: 0 });
    expect(frameAt(track.clock, 2, hold)).toEqual({ i: 2, alpha: 0 });
  });

  it("maps playback time to the step being shown", () => {
    const track = poseTrackFromLog(LOG, stepNumbers)!;
    expect(stepAt(track, 0)).toBe(0);
    expect(stepAt(track, track.clock[track.stepEnd[3]])).toBe(3);
    expect(stepAt(track, track.clock[track.stepEnd[3]] + 0.01)).toBe(4);
    expect(stepAt(track, 1e9)).toBe(run.steps.length - 1);
  });
});

describe("samplePose", () => {
  it("lerps positions and takes the short way round for quaternions", () => {
    const track = { scene: "tabletop", bodies: ["a"], times: [0, 1], clock: [0, 1], stepStart: [0], stepEnd: [1],
      data: [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, -1, 0, 0, 0] }; // same rotation, opposite sign
    const out = [0, 0, 0, 0, 0, 0, 0];
    samplePose(track, 0, 0.5, 0, out);
    expect(out.slice(0, 3)).toEqual([1, 0, 0]);
    expect(out[3]).toBeCloseTo(1);
  });
});

describe("rotate / tcpOffset", () => {
  it("rotates by a w-first quaternion", () => {
    const q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // +90° about z
    const out = [0, 0, 0];
    rotate(q, [1, 0, 0], out);
    expect(out[0]).toBeCloseTo(0);
    expect(out[1]).toBeCloseTo(1);
    rotate(conjugate(q), out, out);
    expect(out[0]).toBeCloseTo(1);
  });

  it("finds a fixed TCP offset in the gripper frame that reproduces every step's reported gripper point", () => {
    const track = poseTrackFromLog(LOG, stepNumbers)!;
    const tcps = run.steps.map((s) => s.truth.gripper.position);
    const off = tcpOffset(track, "gripper", tcps)!;
    const g = track.bodies.indexOf("gripper");
    const pose = new Float64Array(7), w = [0, 0, 0];
    run.steps.forEach((_, s) => {
      samplePose(track, track.stepEnd[s], 0, g, pose);
      rotate([pose[3], pose[4], pose[5], pose[6]], off, w);
      const p = [pose[0] + w[0], pose[1] + w[1], pose[2] + w[2]];
      expect(Math.hypot(p[0] - tcps[s][0], p[1] - tcps[s][1], p[2] - tcps[s][2])).toBeLessThan(0.003);
    });
  });
});

describe("pose track scene", () => {
  const log = (header: object) =>
    [JSON.stringify({ kind: "episode", pose_bodies: ["red_cube"], ...header }),
     JSON.stringify({ kind: "step", step: 0, poses: [[0, 0.2, 0, 0.012, 1, 0, 0, 0]] })].join("\n");

  it("comes from the episode header, defaulting to tabletop for older logs", () => {
    expect(poseTrackFromLog(log({ scene: "kitting" }), [0])?.scene).toBe("kitting");
    expect(poseTrackFromLog(log({}), [0])?.scene).toBe("tabletop");
  });

  it("never lets a header steer the model path", () => {
    expect(poseTrackFromLog(log({ scene: "../../etc" }), [0])?.scene).toBe("tabletop");
  });
});
