import { describe, expect, it } from "vitest";
import { harnessText, passAt, perturbationLabel, taskTitle, versionLabels } from "./labels";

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

describe("harnessText", () => {
  it("maps the harness's fixed strings from older traces to English", () => {
    expect(harnessText("场景已读取")).toBe("scene read");
    expect(harnessText("（达到最大轮数，停止）")).toBe("(max turns reached, stopped)");
    expect(harnessText("规划判断无法完成：场景里没有紫色方块")).toBe("planner: infeasible — 场景里没有紫色方块");
    expect(harnessText("最终检查")).toBe("final check");
    expect(harnessText("场景读取失败")).toBe("scene read failed");
  });

  it("keeps the model's words inside a mapped string", () => {
    expect(harnessText("完成子任务：把 red_cube 放进箱子；把 green_cube 放进箱子"))
      .toBe("subtasks done: 把 red_cube 放进箱子; 把 green_cube 放进箱子");
    expect(harnessText("完成子任务：无；做不到：purple_cube: 不存在")).toBe("subtasks done: none; infeasible: purple_cube: 不存在");
  });

  it("maps postconditions and world-state changes", () => {
    expect(harnessText("red_cube 不在箱子里")).toBe("red_cube not in the tote");
    expect(harnessText("red_cube 不在箱子里（相机没看到它）")).toBe("red_cube not in the tote (not seen by the camera)");
    expect(harnessText("blue_cube 还在箱子里")).toBe("blue_cube still in the tote");
    expect(harnessText("新看到 orange_can")).toBe("newly seen orange_can");
    expect(harnessText("red_cube 离开了箱子")).toBe("red_cube left the tote");
    expect(harnessText("green_cube 进了箱子")).toBe("green_cube entered the tote");
    expect(harnessText("red_cube 移动了 4 cm")).toBe("red_cube moved 4 cm");
  });

  it("leaves English and free text alone", () => {
    expect(harnessText("scene read")).toBe("scene read");
    expect(harnessText("ok=True placed red_cube")).toBe("ok=True placed red_cube");
    expect(harnessText("已成功将 red_cube 放入箱子中。")).toBe("已成功将 red_cube 放入箱子中。");
  });
});

describe("taskTitle", () => {
  it("names known tasks in English and falls back to the goal, then the key", () => {
    expect(taskTitle("fix_tote", "订单只要红色方块和绿色方块")).toBe("Order: red + green; the tote already holds a wrong item");
    expect(taskTitle("red")).toBe("Put the red cube in the tray");
    expect(taskTitle("new_task", "a goal")).toBe("a goal");
    expect(taskTitle("new_task", null)).toBe("new_task");
    expect(taskTitle(null)).toBe("No task");
  });
});
