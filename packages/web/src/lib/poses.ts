// Body poses for the 3D replay. The episode log's header names the posed bodies (`pose_bodies`); every step
// record carries `poses`, the frames that tool call produced: [t, then x y z qw qx qy qz per body] in the MuJoCo
// world frame (z up, metres, quaternions w first). The last frame of a step is the pose at the end of that call.
//
// Parsed and downsampled on the server, so the client receives a compact, flat track; interpolated on the client
// without allocating (all samplers write into caller-owned arrays).

import { parseJsonl } from "./run";

export const POSE_STRIDE = 7; // x y z qw qx qy qz

/** Pause added at every step boundary of the playback clock, so zero-duration calls (get_scene) stay visible. */
export const STEP_GAP_S = 0.45;

export interface PoseTrack {
  /** Sim scene the episode ran in (header `scene`; logs before scenes existed are "tabletop"). */
  scene: string;
  bodies: string[];
  /** Simulation time of each frame (s). */
  times: number[];
  /** Playback clock of each frame (s): simulation time plus STEP_GAP_S per step boundary; non-decreasing. */
  clock: number[];
  /** frames × bodies × POSE_STRIDE, flattened. */
  data: number[];
  /** Per Run.steps index: first and last frame of that call (an instant call has first === last). */
  stepStart: number[];
  stepEnd: number[];
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

const round = (v: number, digits: number) => {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
};

/**
 * Read the pose track of an episode log, downsampled to at most `maxHz` (every step's last frame is always kept).
 * @param stepNumbers env step numbers in Run.steps order, so stepStart / stepEnd line up with the replay's steps
 * @returns null when the log has no poses (episodes recorded before poses were logged)
 */
export function poseTrackFromLog(logText: string, stepNumbers: number[], maxHz = 12.5): PoseTrack | null {
  const { records } = parseJsonl(logText);
  const header = records.find((r) => isObj(r) && r.kind === "episode");
  if (!isObj(header) || !Array.isArray(header.pose_bodies)) return null;
  const bodies = header.pose_bodies.filter((b): b is string => typeof b === "string");
  const width = 1 + bodies.length * POSE_STRIDE;

  const byStep = new Map<number, number[][]>();
  for (const r of records) {
    if (!isObj(r) || r.kind !== "step" || typeof r.step !== "number" || !Array.isArray(r.poses)) continue;
    const frames = r.poses.filter((f): f is number[] => Array.isArray(f) && f.length === width && f.every(Number.isFinite));
    if (frames.length) byStep.set(r.step, frames);
  }
  if (byStep.size === 0) return null;

  const minDt = 1 / maxHz - 1e-6;
  const scene = typeof header.scene === "string" && /^[a-z0-9_-]+$/.test(header.scene) ? header.scene : "tabletop";
  const track: PoseTrack = { scene, bodies, times: [], clock: [], data: [], stepStart: [], stepEnd: [] };
  let clock = 0;
  let lastT: number | null = null;
  stepNumbers.forEach((n, i) => {
    const frames = byStep.get(n);
    if (!frames) {
      // no poses for this call: it ends where the previous one did
      const prev = track.times.length - 1;
      track.stepStart.push(prev);
      track.stepEnd.push(prev);
      return;
    }
    if (i > 0 && track.times.length) clock += STEP_GAP_S;
    let keptT: number | null = null;
    let first = -1;
    frames.forEach((f, j) => {
      const t = f[0];
      const isLast = j === frames.length - 1;
      if (!isLast && keptT !== null && t - keptT < minDt) return;
      if (lastT !== null) clock += Math.max(t - lastT, 0);
      lastT = t;
      keptT = t;
      if (first < 0) first = track.times.length;
      track.times.push(round(t, 3));
      track.clock.push(round(clock, 3));
      for (let k = 1; k < width; k++) {
        const isPos = (k - 1) % POSE_STRIDE < 3;
        track.data.push(round(f[k], isPos ? 5 : 4));
      }
    });
    track.stepStart.push(first);
    track.stepEnd.push(track.times.length - 1);
  });
  return track;
}

// --- sampling --------------------------------------------------------------------------------------------------

/**
 * Frames after which the pose must not blend into the next one: the last frame of each step. The gap on the
 * playback clock between two steps then holds the old pose and the next step starts with a cut, so a change that
 * happened between calls (a delayed slip) shows as the jump it was, not as an invented slide.
 */
export function stepEndMask(track: PoseTrack): Uint8Array {
  const mask = new Uint8Array(track.times.length);
  for (const e of track.stepEnd) if (e >= 0) mask[e] = 1;
  return mask;
}

/** The frame interval containing playback time `t`: frame `i` and the blend `alpha` towards frame i + 1. */
export function frameAt(clock: readonly number[], t: number, hold?: Uint8Array): { i: number; alpha: number } {
  const n = clock.length;
  if (n === 0) return { i: -1, alpha: 0 };
  if (t <= clock[0]) return { i: 0, alpha: 0 };
  if (t >= clock[n - 1]) return { i: n - 1, alpha: 0 };
  let lo = 0, hi = n - 1; // clock[lo] <= t < clock[hi]
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (clock[mid] <= t) lo = mid;
    else hi = mid;
  }
  const span = clock[hi] - clock[lo];
  if (hold?.[lo]) return { i: lo, alpha: 0 };
  return { i: lo, alpha: span > 0 ? (t - clock[lo]) / span : 0 };
}

/** The replay step shown at playback time `t`: the first step whose last frame is at or after t. */
export function stepAt(track: PoseTrack, t: number): number {
  for (let s = 0; s < track.stepEnd.length; s++) {
    if (track.stepEnd[s] >= 0 && track.clock[track.stepEnd[s]] >= t - 1e-9) return s;
  }
  return track.stepEnd.length - 1;
}

/**
 * Interpolated pose of body `b` between frame i and i + 1 into `out` (7 numbers): positions lerped, rotations
 * normalised-lerped along the shorter arc (frames are 40–80 ms apart, so nlerp is indistinguishable from slerp).
 */
export function samplePose(track: PoseTrack, i: number, alpha: number, b: number, out: Float64Array | number[]): void {
  const nb = track.bodies.length;
  const a0 = (i * nb + b) * POSE_STRIDE;
  const j = Math.min(i + 1, track.times.length - 1);
  const a1 = (j * nb + b) * POSE_STRIDE;
  const d = track.data;
  for (let k = 0; k < 3; k++) out[k] = d[a0 + k] + (d[a1 + k] - d[a0 + k]) * alpha;
  let dot = 0;
  for (let k = 3; k < 7; k++) dot += d[a0 + k] * d[a1 + k];
  const sign = dot < 0 ? -1 : 1;
  let norm = 0;
  for (let k = 3; k < 7; k++) {
    out[k] = d[a0 + k] * (1 - alpha) + sign * d[a1 + k] * alpha;
    norm += out[k] * out[k];
  }
  norm = Math.sqrt(norm) || 1;
  for (let k = 3; k < 7; k++) out[k] /= norm;
}

// --- quaternion math (w first, like MuJoCo) --------------------------------------------------------------------

/** Rotate vector v by unit quaternion q = [w, x, y, z]; writes into out (may alias v). */
export function rotate(q: ArrayLike<number>, v: ArrayLike<number>, out: number[] | Float64Array): void {
  const [w, x, y, z] = [q[0], q[1], q[2], q[3]];
  const [vx, vy, vz] = [v[0], v[1], v[2]];
  // t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[0] = vx + w * tx + (y * tz - z * ty);
  out[1] = vy + w * ty + (z * tx - x * tz);
  out[2] = vz + w * tz + (x * ty - y * tx);
}

export function conjugate(q: ArrayLike<number>): [number, number, number, number] {
  return [q[0], -q[1], -q[2], -q[3]];
}

/**
 * Where the scene's gripper point (the TCP the skills report) sits in the gripper body's frame, averaged over the
 * steps that have both: offset = q⁻¹ · (tcp − p). Lets the client draw the fingertip trail from body poses alone.
 */
export function tcpOffset(track: PoseTrack, body: string, tcpPerStep: (readonly number[] | null)[]): [number, number, number] | null {
  const b = track.bodies.indexOf(body);
  if (b < 0) return null;
  const sum = [0, 0, 0];
  let n = 0;
  const pose = new Float64Array(POSE_STRIDE);
  const local = [0, 0, 0];
  tcpPerStep.forEach((tcp, s) => {
    const f = track.stepEnd[s];
    if (!tcp || f === undefined || f < 0) return;
    samplePose(track, f, 0, b, pose);
    rotate(conjugate([pose[3], pose[4], pose[5], pose[6]]), [tcp[0] - pose[0], tcp[1] - pose[1], tcp[2] - pose[2]], local);
    for (let k = 0; k < 3; k++) sum[k] += local[k];
    n += 1;
  });
  return n ? [sum[0] / n, sum[1] / n, sum[2] / n] : null;
}
