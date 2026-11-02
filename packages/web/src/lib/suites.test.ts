import { describe, expect, it } from "vitest";
import {
  cellTone,
  configText,
  costChart,
  dominatedBy,
  type ExperimentLike,
  failureCounts,
  formatTokens,
  groupBySuite,
  harnessRow,
  interestingSeed,
  isBaseline,
  layoutLabels,
  niceTicks,
  paretoFront,
  rateFloor,
  perturbationChips,
  runLabels,
  suiteFromSlug,
  suiteSlug,
  taskMatrix,
} from "./suites";

function exp(id: string, suite: string, created: string, perTask: [string, number, number][] = []): ExperimentLike {
  const successes = perTask.reduce((n, t) => n + t[1], 0);
  const scored = perTask.reduce((n, t) => n + t[2], 0);
  return {
    id, name: `exp ${id}`, created_at: created, suite_version_id: suite, agent_version_id: `agent-${id}`, status: "completed",
    seeds: [1, 2, 3], repeats: 1,
    results: {
      successes, scored, episodes: scored, success_rate: scored ? successes / scored : null, wilson_95: [0.2, 0.9],
      per_task: perTask.map(([task_key, s, n]) => ({ task_key, successes: s, scored: n, episodes: n, success_rate: n ? s / n : null })),
    },
  };
}

const suites = [
  { id: "k1", suite_name: "kitting", version: 1, tasks: [{ key: "pack_a" }, { key: "pack_b" }] },
  { id: "k2", suite_name: "kitting", version: 2, tasks: [{ key: "pack_b" }, { key: "pack_c" }] },
  { id: "s1", suite_name: "delayed-slip", version: 1, tasks: [{ key: "red", perturbations: { slip: 0.5, slip_mode: "delayed" } }] },
];

describe("groupBySuite", () => {
  it("puts every version of a suite in one group, newest activity first, reruns kept apart", () => {
    const groups = groupBySuite(
      [
        exp("a", "k1", "2026-10-20T10:00:00Z"),
        exp("b", "s1", "2026-10-22T10:00:00Z"),
        exp("c", "k2", "2026-10-21T10:00:00Z"),
        exp("d", "s1", "2026-10-23T10:00:00Z"),
      ],
      suites,
    );
    expect(groups.map((g) => g.name)).toEqual(["delayed-slip", "kitting"]);
    expect(groups[0].experiments.map((e) => e.id)).toEqual(["d", "b"]);
    expect(groups[1].versions).toEqual([1, 2]);
    // newest version's order first, then tasks only older versions had
    expect(groups[1].tasks).toEqual(["pack_b", "pack_c", "pack_a"]);
  });

  it("names a suite it has no version for by its id", () => {
    expect(groupBySuite([exp("a", "0123456789ab", "2026-10-20T10:00:00Z", [["t", 1, 1]])], [])[0]).toMatchObject({
      name: "suite 01234567",
      tasks: ["t"],
    });
  });
});

describe("labels", () => {
  it("writes a config generically", () => {
    expect(configText({ mode: "bare", reobserve: true, recovery: "guided", verify: false, budget: null })).toBe(
      "mode=bare · reobserve · recovery=guided",
    );
    expect(configText({ harness: "hierarchical", limits: { turns: 3 } })).toBe('harness=hierarchical · limits={"turns":3}');
  });

  it("lists perturbations, marking ones only some tasks apply", () => {
    expect(perturbationChips(suites[2].tasks)).toEqual(["slip 0.5 · delayed"]);
    expect(
      perturbationChips([
        { key: "a", perturbations: { perception: "colour-depth", depth_noise_m: 0.002 } },
        { key: "b", perturbations: { perception: "colour-depth", extrinsic: [0, 0, 0, 1] } },
      ]),
    ).toEqual(["perception colour-depth", "depth noise m 0.002 (1/2 tasks)", "extrinsic (1/2 tasks)"]);
    expect(perturbationChips([{ key: "a" }])).toEqual([]);
  });

  it("round-trips suite names through the URL", () => {
    expect(suiteFromSlug(suiteSlug("camera / sensor error"))).toBe("camera / sensor error");
    expect(suiteFromSlug("100%")).toBe("100%");
  });

  it("formats token counts compactly", () => {
    expect([formatTokens(812.4), formatTokens(6140), formatTokens(63129), formatTokens(null)]).toEqual(["812", "6.1k", "63k", "—"]);
  });
});

describe("harness rows", () => {
  const episodes = [
    { task_key: "red", seed: 1, repeat_index: 0, status: "failed", metrics: { prompt_tokens: 6000, tool_calls: 3, failures: { unreachable: 2 } } },
    { task_key: "red", seed: 2, repeat_index: 0, status: "succeeded", metrics: { prompt_tokens: 4000, tool_calls: 5, failures: { unreachable: 1, gate_blocked: 1 } } },
    { task_key: "red", seed: 3, repeat_index: 0, status: "error", metrics: { prompt_tokens: 99999 } },
    { task_key: "all", seed: 1, repeat_index: 0, status: "succeeded", metrics: null },
  ];

  it("averages cost over scored episodes only and sums failure codes", () => {
    const e = exp("x", "s1", "2026-10-20T10:00:00Z", [["red", 1, 2], ["all", 1, 1]]);
    const row = harnessRow(e, { id: "agent-x", name: "bare+reobserve", version: 2, config: { mode: "bare", reobserve: true } }, episodes);
    expect(row).toMatchObject({ name: "exp x", harness: "bare+reobserve", version: 2, config: "mode=bare · reobserve", meanTokens: 5000, meanToolCalls: 4 });
    expect(row.failures).toEqual([
      { code: "unreachable", count: 3, episodes: 2 },
      { code: "gate_blocked", count: 1, episodes: 1 },
    ]);
    expect(row.rate).toBeCloseTo(2 / 3);
  });

  it("has no cost and no rate before anything is scored", () => {
    const row = harnessRow(exp("y", "s1", "2026-10-20T10:00:00Z"), undefined, []);
    expect(row).toMatchObject({ harness: "agent-y", rate: null, meanTokens: null, failures: [] });
  });

  it("ignores malformed failure metrics", () => {
    expect(failureCounts([{ task_key: "a", seed: 1, repeat_index: 0, status: "failed", metrics: { failures: { x: "2", y: 0 } } }])).toEqual([]);
  });
});

describe("task matrix", () => {
  it("has one cell per task, empty where the experiment never ran it", () => {
    const m = taskMatrix([exp("a", "k1", "2026-10-20T10:00:00Z", [["pack_a", 2, 3]])], ["pack_a", "pack_b"]);
    expect(m[0].cells).toEqual([
      { task: "pack_a", successes: 2, scored: 3, episodes: 3, rate: 2 / 3 },
      { task: "pack_b", successes: 0, scored: 0, episodes: 0, rate: null },
    ]);
  });

  it("tints failures by how often they happen", () => {
    expect(cellTone(1)).toEqual({ tone: "good", alpha: 0.16 });
    expect(cellTone(0).alpha).toBeCloseTo(0.8);
    expect(cellTone(0.5).alpha).toBeLessThan(cellTone(0).alpha);
    expect(cellTone(null).tone).toBe("none");
  });

  it("races the first failing seed of a cell", () => {
    const eps = [
      { task_key: "red", seed: 3, repeat_index: 0, status: "failed" },
      { task_key: "red", seed: 2, repeat_index: 1, status: "failed" },
      { task_key: "all", seed: 1, repeat_index: 0, status: "failed" },
    ];
    expect(interestingSeed(eps, "red", [1, 2, 3])).toBe(2);
    expect(interestingSeed(eps, "blue", [1, 2, 3])).toBe(1);
    expect(interestingSeed([], "blue", [])).toBeNull();
  });
});

describe("reliability vs cost", () => {
  const points = [
    { id: "bare", x: 5000, rate: 0.53, lo: 0.3, hi: 0.75 },
    { id: "reobserve", x: 7000, rate: 1, lo: 0.8, hi: 1 },
    { id: "verify", x: 11000, rate: 1, lo: 0.8, hi: 1 },
    { id: "plan", x: 15000, rate: 0.95, lo: 0.75, hi: 1 },
  ];

  it("keeps the points nothing beats on both axes", () => {
    expect([...paretoFront(points)].sort()).toEqual(["bare", "reobserve"]);
    expect(dominatedBy(points, "plan")?.id).toBe("reobserve");
    expect(dominatedBy(points, "bare")).toBeNull();
  });

  it("picks round ticks that cover the data", () => {
    expect(niceTicks(15000)).toEqual([0, 5000, 10000, 15000]);
    expect(niceTicks(63129)).toEqual([0, 20000, 40000, 60000, 80000]);
    expect(niceTicks(0)).toEqual([0, 1]);
  });

  it("places points and draws the front as a step line", () => {
    const c = costChart(points, 640, 320, { l: 40, r: 20, t: 20, b: 20 });
    const reob = c.points.find((p) => p.id === "reobserve")!;
    expect(reob.cy).toBeCloseTo(20); // rate 1 at the top
    expect(reob.front).toBe(true);
    expect(c.points.find((p) => p.id === "plan")!.front).toBe(false);
    expect(c.frontPath.startsWith("M")).toBe(true);
    expect(c.frontPath.endsWith("H620.0")).toBe(true);
    expect(c.xTicks.at(-1)!.x).toBeCloseTo(620);
    expect(c.yTicks.map((t) => t.v)).toEqual([0, 0.25, 0.5, 0.75, 1]);
  });

  it("zooms the rate axis to the lowest whisker when every run is at least 50% reliable", () => {
    const high = [
      { id: "a", x: 10, rate: 1, lo: 0.8, hi: 1 },
      { id: "b", x: 20, rate: 13 / 15, lo: 0.62, hi: 0.96 },
    ];
    expect(rateFloor(high)).toBe(0.6);
    expect(rateFloor([{ id: "a", x: 1, rate: 1, lo: 0.7, hi: 1 }])).toBe(0.7);
    expect(rateFloor([...high, { id: "c", x: 5, rate: 0.53, lo: 0.3, hi: 0.75 }])).toBe(0);
    expect(rateFloor([])).toBe(0);
    const c = costChart(high, 100, 100, { l: 0, r: 0, t: 0, b: 0 }, 0.6);
    expect(c.yTicks.map((t) => t.v)).toEqual([0.6, 0.7, 0.8, 0.9, 1]);
    expect(c.yTicks[0].y).toBeCloseTo(100);
    const b = c.points.find((p) => p.id === "b")!;
    expect(b.y0).toBeCloseTo(((1 - 0.62) / 0.4) * 100); // the whisker's low end stays inside the plot
    expect(c.yFloor).toBe(0.6);
  });
});

describe("run labels and label layout", () => {
  it("names reruns of a harness by what sets them apart", () => {
    const rows = [
      { id: "a", name: "bare · delayed slip · step 4", harness: "bare", created_at: "2026-10-25T11:37:00Z" },
      { id: "b", name: "bare · delayed slip · step 1", harness: "bare", created_at: "2026-10-25T11:14:00Z" },
      { id: "c", name: "bare · delayed slip", harness: "bare", created_at: "2026-10-22T15:15:00Z" },
      { id: "d", name: "plan · delayed slip", harness: "plan", created_at: "2026-10-22T15:15:00Z" },
    ];
    const l = runLabels(rows);
    expect([l.get("a"), l.get("b"), l.get("c"), l.get("d")]).toEqual(["bare · step 4", "bare · step 1", "bare · 10-22", "plan"]);
  });

  it("stacks labels that would collide and flips them at the right edge", () => {
    const pos = layoutLabels([{ cx: 100, cy: 50 }, { cx: 110, cy: 50 }, { cx: 590, cy: 200 }], 600);
    expect(pos[0]).toEqual({ x: 109, y: 54, anchor: "start" });
    expect(pos[1].y).toBe(67);
    expect(pos[2]).toMatchObject({ x: 581, anchor: "end" });
  });

  it("moves a label below other marks it would cover", () => {
    // a label right of (10, 0) would run over the marks at x 20 and 30 on the same line
    const [free] = layoutLabels([{ cx: 10, cy: 0 }], 100, { gap: 7, width: 40 });
    expect(free.y).toBe(4);
    const [moved] = layoutLabels([{ cx: 10, cy: 0 }], 100, { gap: 7, width: 40, obstacles: [{ cx: 20, cy: 0 }, { cx: 30, cy: 2 }], mark: [3, 4] });
    expect(moved.y).toBeGreaterThanOrEqual(4 + 7 + 3.5);
    // marks outside the label's span do not move it
    const [kept] = layoutLabels([{ cx: 10, cy: 0 }], 100, { gap: 7, width: 40, obstacles: [{ cx: 80, cy: 0 }], mark: [3, 4] });
    expect(kept.y).toBe(4);
  });
});

describe("baselines", () => {
  it("are the plain bare and verify presets, with nothing switched on but run limits", () => {
    expect(isBaseline({ mode: "bare" })).toBe(true);
    expect(isBaseline({ mode: "verify", model: "x", max_turns: 30 })).toBe(true);
    expect(isBaseline({ mode: "bare", reobserve: true })).toBe(false);
    expect(isBaseline({ mode: "hierarchical" })).toBe(false);
    expect(isBaseline(undefined)).toBe(false);
  });
});
