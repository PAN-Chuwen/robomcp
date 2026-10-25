import { describe, expect, it } from "vitest";
import { failuresBySeed, outcomeGrid } from "./outcomes";

const ep = (task_key: string, seed: number, repeat_index: number, status: string) => ({
  id: `${task_key}-${seed}-${repeat_index}`,
  task_key,
  seed,
  repeat_index,
  status,
  success: status === "succeeded" ? true : status === "failed" ? false : null,
});

describe("outcomeGrid", () => {
  const episodes = [
    ep("red", 1, 0, "failed"),
    ep("red", 1, 1, "failed"),
    ep("red", 2, 0, "succeeded"),
    ep("red", 2, 1, "running"),
    ep("all", 2, 1, "error"),
    ep("extra", 1, 0, "queued"),
  ];
  const grid = outcomeGrid(episodes, [1, 2], 2, ["all", "red"]);

  it("has one column per (seed, repeat), repeats of a seed adjacent, a gap before each new seed", () => {
    expect(grid.columns).toEqual([
      { seed: 1, repeat: 0, firstOfSeed: false },
      { seed: 1, repeat: 1, firstOfSeed: false },
      { seed: 2, repeat: 0, firstOfSeed: true },
      { seed: 2, repeat: 1, firstOfSeed: false },
    ]);
  });

  it("keeps the given task order and appends tasks that only appear in episodes", () => {
    expect(grid.rows.map((r) => r.task)).toEqual(["all", "red", "extra"]);
  });

  it("places each episode in its cell and leaves missing ones empty", () => {
    const red = grid.rows[1];
    expect(red.cells.map((c) => c?.status ?? null)).toEqual(["failed", "failed", "succeeded", "running"]);
    expect(grid.rows[0].cells.map((c) => c?.status ?? null)).toEqual([null, null, null, "error"]);
  });

  it("scores only succeeded and failed cells (error and unfinished are not scored)", () => {
    expect(grid.rows[1]).toMatchObject({ successes: 1, scored: 3 });
    expect(grid.rows[0]).toMatchObject({ successes: 0, scored: 0 });
  });

  it("ignores episodes outside the seed / repeat spec", () => {
    const g = outcomeGrid([ep("red", 9, 0, "failed")], [1], 1);
    expect(g.rows[0].cells).toEqual([null]);
  });
});

describe("failuresBySeed", () => {
  it("counts scored failures per seed across tasks", () => {
    const g = outcomeGrid([ep("a", 1, 0, "failed"), ep("b", 1, 0, "failed"), ep("a", 2, 0, "succeeded"),
      ep("b", 2, 0, "error")], [1, 2], 1);
    expect(failuresBySeed(g)).toEqual([
      { seed: 1, failed: 2, scored: 2 },
      { seed: 2, failed: 0, scored: 1 },
    ]);
  });
});
