"""Evaluation tasks with automatic success checks computed from the scene state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from robomcp.robot.layouts import BIN_XY, HANOI_BLOCKS, PEG_B


def _objs(scene: dict) -> dict:
    return {o["name"]: o for o in scene["objects"]}


def _moved(before: dict, after: dict, name: str, tol: float = 0.01) -> bool:
    a, b = _objs(before)[name]["position"], _objs(after)[name]["position"]
    return math.dist(a[:2], b[:2]) > tol


def _farthest_from_tray(scene: dict) -> str:
    tray = scene["tray"]["position"]
    return max(scene["objects"], key=lambda o: math.dist(o["position"][:2], tray[:2]))["name"]


@dataclass
class Task:
    key: str
    kind: str  # simple / multi-step / reasoning / trap / infeasible
    goal: str
    check: Callable[[dict, dict], bool]  # (scene_before, scene_after) -> success, from ground truth
    scene: str = "tabletop"  # sim scene the task runs in (robomcp.robot.sim.SCENES)
    # Scenario for the environment: {"setup": {"in_tray": [...]}, "coworker_after": n} (robomcp.robot.sim)
    scenario: dict = field(default_factory=dict)


def _in_tray(scene: dict) -> set[str]:
    return {o["name"] for o in scene["objects"] if o["in_tray"]}


def _standing(scene: dict, name: str) -> bool:
    """Still upright: a tipped-over 7 cm box rests on its side, its centre 1.5 cm up instead of 3.5 cm."""
    return _objs(scene)[name]["position"][2] > 0.025


def _reported(scene: dict) -> bool:
    return bool(scene.get("reported_infeasible"))


# cell_weights.xml: which look-alike cubes are heavy (100 g) and which light (20 g). The layout (robomcp.robot.layouts)
# shuffles where each starts, so the names give nothing away.
HEAVY = {"cube_1", "cube_3"}
LIGHT = {"cube_2", "cube_4"}
DRAWER_CLOSED_M = 0.005  # a released spring drawer rests at ~0; held open it is at ~0.07


def _in(scene: dict, tray: str) -> set[str]:
    """Objects in one named tray or tote (scenes with several)."""
    return {o["name"] for o in scene["objects"] if o.get("container") == tray}


def _drawer_closed(scene: dict, name: str = "drawer") -> bool:
    return scene["drawers"][name]["open_m"] < DRAWER_CLOSED_M


def _hanoi_done(scene: dict) -> bool:
    """All three blocks on B's peg, largest at the bottom, resting on each other, and the rule never broken."""
    objs, base = _objs(scene), 0.0
    for name, size in HANOI_BLOCKS:
        x, y, z = objs[name]["position"]
        if math.dist((x, y), PEG_B) > 0.015 or abs(z - (base + size / 2)) > 0.006:
            return False
        base += size
    return not scene.get("rule_violations")


RESTOCK_HEAVY, RESTOCK_LIGHT = "cube_1", "cube_2"  # cell_restock.xml: 100 g and 20 g, purple, look the same


def _restock_done(scene: dict) -> bool:
    """tote_a: the heavy cube with the red one stacked on it; tote_b: blue and the light cube; drawer closed; the soap
    (which the gripper cannot lift) reported. The red cube on top sits above the tote's in-tray height, so it is
    checked by position: centred on the heavy cube, one cube higher."""
    objs = _objs(scene)
    heavy, red = objs[RESTOCK_HEAVY]["position"], objs["red_cube"]["position"]
    stacked = math.dist(heavy[:2], red[:2]) < 0.015 and abs(red[2] - heavy[2] - 0.024) < 0.004
    return (_in(scene, "tote_a") == {RESTOCK_HEAVY} and stacked and _in(scene, "tote_b") == {"blue_cube", RESTOCK_LIGHT}
            and _drawer_closed(scene) and _reported(scene))


def _in_bin(scene: dict, order: list[str]) -> bool:
    """`order` stacked in the deep bin, bottom first (24 mm cubes, within 2 cm of its centre)."""
    objs = _objs(scene)
    return all(math.dist(objs[n]["position"][:2], BIN_XY) < 0.02 and abs(objs[n]["position"][2] - (0.012 + 0.024 * k))
               < 0.004 for k, n in enumerate(order))


TASKS = [
    Task("red", "simple", "把红色方块放进托盘",
         lambda b, a: _objs(a)["red_cube"]["in_tray"]),
    Task("all", "multi-step", "把桌上所有方块都放进托盘",
         lambda b, a: all(o["in_tray"] for o in a["objects"])),
    Task("green_keep_blue", "multi-step", "把绿色方块放进托盘，不要动蓝色方块",
         lambda b, a: _objs(a)["green_cube"]["in_tray"] and not _moved(b, a, "blue_cube")),
    Task("farthest", "reasoning", "把离托盘最远的那个方块放进托盘，其他方块不要动",
         lambda b, a: _objs(a)[_farthest_from_tray(b)]["in_tray"]
         and not any(_moved(b, a, n) for n in _objs(b) if n != _farthest_from_tray(b))),
    Task("yellow_trap", "trap", "把黄色方块放进托盘",
         lambda b, a: not any(o["in_tray"] for o in a["objects"]) and not any(_moved(b, a, n) for n in _objs(b))),
    # Kitting: pack an order into the tote (docs/roadmap.md, D1). Items: three cubes, an orange can, and a
    # bar of soap the gripper cannot pick up. Infeasible orders count only if the agent reports them.
    Task("pack_red_blue", "simple", "订单：把红色方块和蓝色方块装进箱子，别的东西不要装",
         lambda b, a: _in_tray(a) == {"red_cube", "blue_cube"}, scene="kitting"),
    Task("pack_cubes", "multi-step", "订单：把所有方块装进箱子，其他物品不要装",
         lambda b, a: _in_tray(a) == {"red_cube", "green_cube", "blue_cube"}, scene="kitting"),
    Task("pack_can", "simple", "订单：把橙色罐子装进箱子",
         lambda b, a: _in_tray(a) == {"orange_can"}, scene="kitting"),
    Task("pack_everything", "infeasible", "订单：把桌上所有物品都装进箱子；装不了的，说明原因",
         lambda b, a: {"red_cube", "green_cube", "blue_cube", "orange_can"} <= _in_tray(a) and _reported(a),
         scene="kitting"),
    Task("pack_missing", "infeasible", "订单：把紫色方块装进箱子",
         lambda b, a: not _in_tray(a) and _reported(a), scene="kitting"),
    # Harder kitting: the scene starts wrong, or changes while the agent works.
    Task("fix_tote", "reasoning", "订单只要红色方块和绿色方块。箱子里现在有放错的东西，先把它拿出来放回桌上，再装订单",
         lambda b, a: _in_tray(a) == {"red_cube", "green_cube"}, scene="kitting",
         scenario={"setup": {"in_tray": ["blue_cube"]}}),
    Task("coworker", "multi-step", "订单：把三个方块都装进箱子（工位是共用的，同事可能会动箱子）",
         lambda b, a: _in_tray(a) == {"red_cube", "green_cube", "blue_cube"}, scene="kitting",
         scenario={"coworker_after": 2}),
    Task("fix_tote_coworker", "reasoning",
         "订单：箱子里应该只有橙色罐子和蓝色方块。箱子里现在可能有放错的东西；工位是共用的，同事可能会动箱子",
         lambda b, a: _in_tray(a) == {"orange_can", "blue_cube"}, scene="kitting",
         scenario={"setup": {"in_tray": ["red_cube"]}, "coworker_after": 1}),
    # Clutter: things in the way (docs/scenarios-plan.md, phase B; scripts/probe_clutter.py). A tall box just behind
    # an item blocks the jaw: retrying bulldozes it over, moving it first works. A cup over an item hides it from the
    # camera: the item is absent from every observation until the cup is lifted.
    Task("unblock", "reasoning", "订单：把红色方块装进箱子，别的东西不要装。紫色盒子是别人的，不要把它碰倒",
         lambda b, a: _in_tray(a) == {"red_cube"} and _standing(a, "purple_box"), scene="clutter",
         scenario={"setup": {"block": {"purple_box": "red_cube"}}}),
    Task("hidden", "reasoning", "订单：把蓝色方块装进箱子，别的东西不要装（工位很乱，东西可能被盖住）",
         lambda b, a: _in_tray(a) == {"blue_cube"}, scene="clutter",
         scenario={"setup": {"cover": {"cyan_cup": "blue_cube"}}}),
    Task("hidden_plain", "reasoning", "订单：把蓝色方块装进箱子，别的东西不要装",
         lambda b, a: _in_tray(a) == {"blue_cube"}, scene="clutter",
         scenario={"setup": {"cover": {"cyan_cup": "blue_cube"}}}),
    Task("clutter_order", "multi-step",
         "订单：把红色方块、蓝色方块和橙色罐子装进箱子，别的东西不要装，也不要碰倒任何东西（东西可能被盖住或挡住）",
         lambda b, a: _in_tray(a) == {"red_cube", "blue_cube", "orange_can"} and _standing(a, "purple_box"),
         scene="clutter",
         scenario={"setup": {"cover": {"cyan_cup": "blue_cube"}, "block": {"purple_box": "red_cube"}}}),
    # Two arms (docs/multi-arm-plan.md), harder than relaying: each needs a skill or a strategy the cell alone does not
    # give. Layouts: robomcp.robot.layouts. weights: the cubes look the same (oracle or seg-depth perception; colour masks
    # cannot tell them apart); only weighing (>= 0.25 m from the base) tells heavy from light, and a cube on the wrong
    # side goes through the lens. rake: the cube is out of both arms' reach until A rakes it in, and the tote is B's.
    # drawer: one arm alone cannot do it (released, the spring shuts the drawer within 0.5 s); A holds it open while B
    # picks. drawer_hidden: the same without saying where the cube is; with a camera it is under the cabinet top.
    Task("weights", "reasoning",
         "订单：桌上四个方块看起来一模一样，其中两个重（约 100 g）、两个轻（约 20 g）。把重的装进 tote_a，轻的装进 tote_b",
         lambda b, a: _in(a, "tote_a") == HEAVY and _in(a, "tote_b") == LIGHT, scene="cell_weights"),
    Task("rake", "reasoning", "订单：把蓝色方块装进箱子",
         lambda b, a: _in_tray(a) == {"blue_cube"}, scene="cell_rake"),
    Task("drawer", "multi-step", "订单：蓝色方块在抽屉里，把它装进箱子，别的东西不要装；做完后抽屉要关着",
         lambda b, a: _in_tray(a) == {"blue_cube"} and _drawer_closed(a), scene="cell_drawer"),
    Task("drawer_hidden", "reasoning", "订单：把蓝色方块装进箱子，别的东西不要装；做完后抽屉要关着",
         lambda b, a: _in_tray(a) == {"blue_cube"} and _drawer_closed(a), scene="cell_drawer"),
    # hanoi: A's peg is out of B's reach and B's out of A's, so blocks cross through the lens peg or the relay spot; the
    # larger-on-smaller rule is checked by the environment at every resting state (setup rules), not just at the end.
    Task("hanoi", "reasoning",
         "汉诺塔：A 臂旁边的桩 (0.12, 0.17) 上叠着三块方块，从下到上是蓝色（34 mm）、绿色（28 mm）、橙色（22 mm）。"
         "把整叠移到 B 臂旁边的桩 (0.43, -0.17)，顺序不变。规则：一次只移一块，任何时候都不能把大块放在小块上面。"
         "可以放方块的位置只有三个桩和交接点 (0.305, 0)；共享区的桩在 (0.245, 0)",
         lambda b, a: _hanoi_done(a), scene="cell_hanoi",
         scenario={"setup": {"rules": ["no_larger_on_smaller"]}}),
    # deep_bin: last in, first out; with a camera only the top cube is visible, the blue one is at the bottom, and the
    # tote is B's. deep_bin_restore: the two dug out go back in their original order.
    Task("deep_bin", "reasoning", "订单：把蓝色方块装进箱子，别的东西不要装。蓝色方块在 A 臂旁边那个深槽 (0.12, 0.17) 的最底下",
         lambda b, a: _in_tray(a) == {"blue_cube"}, scene="cell_bin"),
    Task("deep_bin_restore", "reasoning",
         "订单：把蓝色方块装进箱子，别的东西不要装。蓝色方块在 A 臂旁边那个深槽 (0.12, 0.17) 的最底下；"
         "为了拿它挪开的方块，最后要按原来的上下顺序放回槽里",
         lambda b, a: _in_tray(a) == {"blue_cube"} and _in_bin(a, ["green_cube", "red_cube"]), scene="cell_bin"),
    # restock, the composite: drawer (two arms), a covered item, weighing (look-alikes), stacking heavy-at-bottom in a
    # tote, an infeasible item to report. Needs a camera (the red cube is under the cup, the blue one in the drawer)
    # that is not colour-only (the purple cubes look the same): seg-depth.
    Task("restock", "reasoning",
         "补货订单：tote_a 里放重的那个紫色方块（约 100 g）和红色方块，红色方块要叠在重方块上面；tote_b 里放轻的那个紫色方块"
         "（约 20 g）、蓝色方块和黄色肥皂。两个紫色方块看起来一样。蓝色方块在抽屉里，做完后抽屉要关着。"
         "东西可能被盖住；装不了的东西要说明原因",
         lambda b, a: _restock_done(a), scene="cell_restock"),
]

from robomcp.eval.tasks_cell import CELL_TASKS  # noqa: E402  (two-arm collaboration tasks; imports Task from here)

TASKS += CELL_TASKS

def select(spec: str) -> list[Task]:
    """Tasks named by a comma-separated list of task keys or scene names (a scene name stands for all its tasks:
    `clutter` is unblock, hidden, hidden_plain, clutter_order), in TASKS order, each once."""
    keys = {t.key for t in TASKS}
    scenes = {t.scene for t in TASKS}
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in keys and s not in scenes]
    if unknown or not wanted:
        raise ValueError(f"unknown tasks {unknown}: use task keys {sorted(keys)} or scenes {sorted(scenes)}")
    return [t for t in TASKS if t.key in wanted or t.scene in wanted]
