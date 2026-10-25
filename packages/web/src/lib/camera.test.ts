import { describe, expect, it } from "vitest";
import { type Cloud, fitView, type Sphere, sweptSpheres, viewBasis } from "./camera";
import type { PoseTrack } from "./poses";

const track = (bodies: string[], frames: number[][][]): PoseTrack => ({
  scene: "kitting",
  bodies,
  times: frames.map((_, i) => i),
  clock: frames.map((_, i) => i),
  data: frames.flat(2),
  stepStart: [0],
  stepEnd: [frames.length - 1],
});
const ID = [1, 0, 0, 0];

describe("sweptSpheres", () => {
  const spheres = new Map<string, Sphere>([
    ["gripper", { center: [0, 0, 0.05], radius: 0.02 }],
    ["cube", { center: [0, 0, 0], radius: 0.01 }],
  ]);

  it("places each body's sphere at every frame", () => {
    const t = track(["gripper", "cube"], [
      [[0.1, 0, 0.2, ...ID], [0.2, 0.1, 0.01, ...ID]],
      [[0.3, -0.1, 0.4, ...ID], [0.2, 0.1, 0.01, ...ID]],
    ]);
    const c = sweptSpheres([t], spheres)!;
    expect(c.radii).toEqual([0.02, 0.02, 0.01, 0.01]);
    expect(c.centers.slice(0, 6).map((v) => +v.toFixed(3))).toEqual([0.1, 0, 0.25, 0.3, -0.1, 0.45]);
  });

  it("rotates the sphere centre with the body", () => {
    // 180° about x: the centre 5 cm up the body's z ends up 5 cm below the origin
    const t = track(["gripper"], [[[0, 0, 0.3, 0, 1, 0, 0]]]);
    expect(sweptSpheres([t], spheres)!.centers[2]).toBeCloseTo(0.25);
  });

  it("unions several tracks and skips bodies without a sphere", () => {
    const a = track(["cube", "world"], [[[0, 0, 0, ...ID], [9, 9, 9, ...ID]]]);
    const b = track(["cube"], [[[0.5, 0, 0, ...ID]]]);
    expect(sweptSpheres([a, b], spheres)!.centers).toEqual([0, 0, 0, 0.5, 0, 0]);
    expect(sweptSpheres([track(["world"], [[[0, 0, 0, ...ID]]])], spheres)).toBeNull();
  });
});

describe("fitView", () => {
  // an arm-like cloud: a tall column near the base, a tote off to one side, items on the floor
  const cloud: Cloud = { centers: [], radii: [] };
  for (let z = 0.05; z <= 0.4; z += 0.05) { cloud.centers.push(0.02, 0, z); cloud.radii.push(0.04); }
  for (const [x, y] of [[0.12, 0.2], [0.27, 0.05], [0.18, -0.09], [0.15, 0.02]]) { cloud.centers.push(x, y, 0.012); cloud.radii.push(0.02); }
  cloud.centers.push(0.12, 0.2, 0.01); cloud.radii.push(0.09); // the tote
  const dir = [0.55, -0.51, 0.38];
  const up = [0, 0, 1];
  const FOV = 30;

  /** NDC extents of every sphere: [xmin, xmax, ymin, ymax]. */
  function extents(pos: number[], aspect: number) {
    const { back, right, up: u } = viewBasis(dir, up);
    const t = Math.tan((FOV * Math.PI) / 360);
    const out = [Infinity, -Infinity, Infinity, -Infinity];
    cloud.radii.forEach((r, i) => {
      const p = [0, 1, 2].map((k) => cloud.centers[3 * i + k] - pos[k]);
      const depth = -(p[0] * back[0] + p[1] * back[1] + p[2] * back[2]);
      const x = (p[0] * right[0] + p[1] * right[1] + p[2] * right[2]) / (depth * t * aspect);
      const y = (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) / (depth * t);
      const rx = (r * Math.sqrt(1 + (t * aspect) ** 2)) / (depth * t * aspect);
      const ry = (r * Math.sqrt(1 + t * t)) / (depth * t);
      out[0] = Math.min(out[0], x - rx); out[1] = Math.max(out[1], x + rx);
      out[2] = Math.min(out[2], y - ry); out[3] = Math.max(out[3], y + ry);
    });
    return out;
  }

  for (const aspect of [16 / 10, 1, 0.6, 2.4]) {
    it(`fits every sphere inside the margin, tight and centred, at aspect ${aspect.toFixed(2)}`, () => {
      const { pos } = fitView(cloud, dir, up, FOV, aspect, 0.1);
      const [x0, x1, y0, y1] = extents(pos, aspect);
      for (const v of [x0, x1, y0, y1]) expect(Math.abs(v)).toBeLessThanOrEqual(0.902) // the test widens radii with the full slant, the fit with the margin's;
      expect(Math.max(x1 - x0, y1 - y0)).toBeGreaterThan(1.75); // the limiting axis spans the frame
      expect(Math.abs(x0 + x1)).toBeLessThan(0.03); // centred on both axes
      expect(Math.abs(y0 + y1)).toBeLessThan(0.03);
    });
  }

  it("backs off on narrow views, where the width limits", () => {
    const d = [2.4, 1.6, 1, 0.6, 0.4].map((a) => fitView(cloud, dir, up, FOV, a).distance);
    for (let i = 1; i < d.length; i++) expect(d[i]).toBeGreaterThanOrEqual(d[i - 1] - 1e-9);
    expect(d[4]).toBeGreaterThan(d[0] * 1.3);
  });

  it("puts the camera along dir from the target", () => {
    const { pos, target, distance } = fitView(cloud, dir, up, FOV, 1.6);
    const n = Math.hypot(...dir);
    pos.forEach((v, k) => expect(v).toBeCloseTo(target[k] + (dir[k] / n) * distance));
  });
});
