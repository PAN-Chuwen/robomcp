"""Evaluation tasks with automatic success checks computed from the scene state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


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
    scene: str = "tabletop"  # sim scene the task runs in (robomcp.sim.SCENES)
    # Scenario for the environment: {"setup": {"in_tray": [...]}, "coworker_after": n} (robomcp.sim)
    scenario: dict = field(default_factory=dict)


def _in_tray(scene: dict) -> set[str]:
    return {o["name"] for o in scene["objects"] if o["in_tray"]}


def _standing(scene: dict, name: str) -> bool:
    """Still upright: a tipped-over 7 cm box rests on its side, its centre 1.5 cm up instead of 3.5 cm."""
    return _objs(scene)[name]["position"][2] > 0.025


def _reported(scene: dict) -> bool:
    return bool(scene.get("reported_infeasible"))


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
]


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
