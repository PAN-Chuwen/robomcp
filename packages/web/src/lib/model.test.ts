import { describe, expect, it } from "vitest";
import { groupGeoms, materialKey, meshViews } from "./model";

describe("meshViews", () => {
  it("reads vertices then triangle indices at each mesh's byte offset", () => {
    const buf = new ArrayBuffer(2 * (3 * 4 * 3 + 3 * 4));
    const a = new Float32Array(buf, 0, 9);
    a.set([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    new Uint32Array(buf, 36, 3).set([0, 1, 2]);
    new Float32Array(buf, 48, 9).set([5, 5, 5, 6, 5, 5, 5, 6, 5]);
    new Uint32Array(buf, 84, 3).set([2, 1, 0]);
    const [m0, m1] = meshViews(buf, [
      { name: "a", offset: 0, vertices: 3, faces: 1 },
      { name: "b", offset: 48, vertices: 3, faces: 1 },
    ]);
    expect([...m0.indices]).toEqual([0, 1, 2]);
    expect(m1.positions[0]).toBe(5);
    expect([...m1.indices]).toEqual([2, 1, 0]);
  });

  it("refuses a mesh that runs past the buffer", () => {
    expect(() => meshViews(new ArrayBuffer(8), [{ name: "x", offset: 0, vertices: 3, faces: 1 }])).toThrow(/outside/);
  });
});

describe("materialKey / groupGeoms", () => {
  it("separates the yellow printed parts from the black motors and skips the table plane", () => {
    expect(materialKey([1, 0.82, 0.12, 1])).toBe("plastic");
    expect(materialKey([0.1, 0.1, 0.1, 1])).toBe("motor");
    const groups = groupGeoms({
      name: "base",
      geoms: [
        { type: "plane", size: [0, 0, 0.05], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1] },
        { type: "mesh", mesh: 0, size: [], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 0.82, 0.12, 1] },
        { type: "mesh", mesh: 2, size: [], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [0.1, 0.1, 0.1, 1] },
        { type: "mesh", mesh: 1, size: [], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 0.82, 0.12, 1] },
      ],
    });
    expect([...groups.keys()]).toEqual(["plastic", "motor"]);
    expect(groups.get("plastic")!.map((g) => g.mesh)).toEqual([0, 1]);
  });
});
