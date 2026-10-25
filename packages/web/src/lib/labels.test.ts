import { describe, expect, it } from "vitest";
import { passAt, perturbationLabel, versionLabels } from "./labels";

describe("perturbationLabel", () => {
  it("names the injection every task shares", () => {
    const tasks = ["red", "all"].map((key) => ({ key, perturbations: { slip: 0.5, slip_mode: "delayed" } }));
    expect(perturbationLabel(tasks)).toBe("slip 0.5 · delayed");
  });

  it("says when tasks differ or inject nothing", () => {
    expect(perturbationLabel([{ key: "a", perturbations: { slip: 0.5 } }, { key: "b" }])).toBe("mixed perturbations");
    expect(perturbationLabel([{ key: "a" }, { key: "b", perturbations: { slip: 0 } }])).toBe("no failure injection");
    expect(perturbationLabel([])).toBeNull();
  });
});

describe("versionLabels / passAt", () => {
  it("labels known versions and falls back to a short id", () => {
    const l = versionLabels([{ id: "a1", name: "bare", version: 2 }], []);
    expect(l.agent("a1")).toBe("bare v2");
    expect(l.suite("0123456789")).toBe("01234567");
  });

  it("finds pass^k for one k", () => {
    expect(passAt([{ k: 1, value: 0.5 }], 1)).toBe(0.5);
    expect(passAt([{ k: 1, value: 0.5 }], 2)).toBeNull();
  });
});
