// Camera framing for the 3D replay: the spheres every body sweeps through over the episode (each body's bounding
// sphere carried along the pose track), and the camera that fits them in a view of a given aspect. All in the
// MuJoCo world frame (z up, metres); the scene converts to three.js.

import { POSE_STRIDE, type PoseTrack, rotate } from "./poses";

export type Vec3 = [number, number, number];

/** A body's bounding sphere in its own frame. */
export interface Sphere {
  center: Vec3;
  radius: number;
}

/** World-frame spheres: centres flattened as x y z, one radius each. */
export interface Cloud {
  centers: number[];
  radii: number[];
}

/**
 * Every body's sphere at every frame of the given tracks (several tracks: the race, where lanes share one
 * framing). Bodies without a sphere (the world) are skipped. Null when nothing is posed.
 */
export function sweptSpheres(tracks: PoseTrack[], spheres: Map<string, Sphere>): Cloud | null {
  const centers: number[] = [];
  const radii: number[] = [];
  const c = [0, 0, 0];
  for (const track of tracks) {
    const nb = track.bodies.length;
    const d = track.data;
    track.bodies.forEach((name, b) => {
      const s = spheres.get(name);
      if (!s) return;
      for (let i = 0; i < track.times.length; i++) {
        const o = (i * nb + b) * POSE_STRIDE;
        rotate([d[o + 3], d[o + 4], d[o + 5], d[o + 6]], s.center, c);
        centers.push(d[o] + c[0], d[o + 1] + c[1], d[o + 2] + c[2]);
        radii.push(s.radius);
      }
    });
  }
  return radii.length ? { centers, radii } : null;
}

const dot3 = (a: readonly number[], i: number, b: readonly number[]) => a[i] * b[0] + a[i + 1] * b[1] + a[i + 2] * b[2];
const cross = (a: readonly number[], b: readonly number[]): Vec3 => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
];
const unit = (v: readonly number[]): Vec3 => {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
};

/** The camera basis for a view along −dir with the screen's up as close to `up` as possible. */
export function viewBasis(dir: readonly number[], up: readonly number[]): { back: Vec3; right: Vec3; up: Vec3 } {
  const back = unit(dir);
  const right = unit(cross([-back[0], -back[1], -back[2]], up));
  return { back, right, up: cross(right, [-back[0], -back[1], -back[2]]) };
}

/**
 * Camera position and target that fit every sphere of `cloud` in a perspective view looking along −`dir` (dir
 * points from the target to the camera), keeping `margin` (0.08 = 8%) of the half-width / half-height free on each
 * side, and centred on screen. The distance is the smallest at which every sphere is inside; the centre is refined
 * twice, since perspective shifts it as the distance changes.
 */
export function fitView(cloud: Cloud, dir: readonly number[], up: readonly number[], fovDeg: number, aspect: number, margin = 0.08): { pos: Vec3; target: Vec3; distance: number } {
  const basis = viewBasis(dir, up);
  const ty = Math.tan((fovDeg * Math.PI) / 360) * (1 - margin);
  const tx = ty * (aspect > 0 ? aspect : 1);
  const n = cloud.radii.length;
  // each sphere in camera axes (x right, y up, z towards the camera), and its radius widened for the frustum's slant
  const xs = new Float64Array(n), ys = new Float64Array(n), zs = new Float64Array(n);
  const rx = Math.sqrt(1 + tx * tx), ry = Math.sqrt(1 + ty * ty);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) {
    xs[i] = dot3(cloud.centers, 3 * i, basis.right);
    ys[i] = dot3(cloud.centers, 3 * i, basis.up);
    zs[i] = dot3(cloud.centers, 3 * i, basis.back);
    const r = cloud.radii[i];
    x0 = Math.min(x0, xs[i] - r); x1 = Math.max(x1, xs[i] + r);
    y0 = Math.min(y0, ys[i] - r); y1 = Math.max(y1, ys[i] + r);
    z0 = Math.min(z0, zs[i] - r); z1 = Math.max(z1, zs[i] + r);
  }
  let cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const cz = (z0 + z1) / 2;
  let distance = 0;
  for (let pass = 0; pass < 3; pass++) {
    // smallest distance D with |x − cx| + r·√(1+t²) ≤ (D − (z − cz))·t for every sphere, on both axes
    distance = 0;
    for (let i = 0; i < n; i++) {
      const r = cloud.radii[i];
      const dz = zs[i] - cz;
      distance = Math.max(distance, dz + (Math.abs(xs[i] - cx) + r * rx) / tx, dz + (Math.abs(ys[i] - cy) + r * ry) / ty);
    }
    if (pass === 2) break;
    // recentre: shift by the middle of the projected extent, scaled back to the target's depth
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const depth = distance - (zs[i] - cz);
      const r = cloud.radii[i];
      a0 = Math.min(a0, (xs[i] - cx - r * rx) / depth); a1 = Math.max(a1, (xs[i] - cx + r * rx) / depth);
      b0 = Math.min(b0, (ys[i] - cy - r * ry) / depth); b1 = Math.max(b1, (ys[i] - cy + r * ry) / depth);
    }
    cx += ((a0 + a1) / 2) * distance;
    cy += ((b0 + b1) / 2) * distance;
  }
  const { back, right, up: u } = basis;
  const target = [0, 1, 2].map((k) => right[k] * cx + u[k] * cy + back[k] * cz) as Vec3;
  return { pos: [0, 1, 2].map((k) => target[k] + back[k] * distance) as Vec3, target, distance };
}
