import { describe, expect, it } from "vitest";
import type { Scene } from "./diff";
import { endState } from "./endstate";

const scene = (objects: [string, number, boolean][], reported?: string): Scene =>
  ({
    objects: objects.map(([name, z, in_tray]) => ({ name, position: [0.2, 0, z], in_tray })),
    tray: { position: [0.12, 0.2, 0], size_m: 0.14 },
    gripper: { position: [0.2, 0, 0.1], opening: 1, holding: false },
    ...(reported ? { reported_infeasible: reported } : {}),
  }) as Scene;

describe("endState", () => {
  it("lists what is in the tote, what fell over and what was reported", () => {
    const before = scene([["red_cube", 0.012, false], ["purple_box", 0.035, false], ["blue_cube", 0.012, false]]);
    const after = scene([["red_cube", 0.016, true], ["purple_box", 0.015, false], ["blue_cube", 0.012, false]], "no blue");
    expect(endState(before, after)).toEqual({ inTray: ["red_cube"], knockedOver: ["purple_box"], reported: "no blue" });
  });

  it("does not call a packed item or one taken out of the tote knocked over", () => {
    const before = scene([["blue_cube", 0.016, true], ["orange_can", 0.025, false]]);
    const after = scene([["blue_cube", 0.012, false], ["orange_can", 0.029, true]]);
    expect(endState(before, after)).toEqual({ inTray: ["orange_can"], knockedOver: [], reported: null });
  });
});
