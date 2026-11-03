"""What the two-arm skeletons share (docs/multi-arm-plan.md, "Coordination harnesses"): the cell's geometry in code
(reach rings, the lens both arms reach, an arm's zone from its observed tip), the checks run before anything moves
(check_action: reach and holding state; lens_conflict: one arm in the lens at a time), running one wave of actions
(execute: two arms' actions go out as one run_parallel, so they start on the same step) and the state-action
history the critics read.

The skeletons themselves are robomcp.agent.skeletons.central_critique (HMAS-2, 2309.15943), .dialog (RoCo,
2307.04738) and .dag (DAG-Plan 2406.09953, LLM+MAP 2503.17309); central is the classic skeleton with the TwoArm plugin.
Every one is a single agent group on the lockstep clock. Geometry comes from code, decisions from the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json, trays_in
from robomcp.robot.layouts import ARM_BASES, ARM_FACING
from robomcp.server.tools import MOTION_TOOLS

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult

REACH = (0.12, 0.35)  # the ring each arm reaches (IK residual <= 4 mm, docs/multi-arm-plan.md)
REACH_BEARING = math.radians(102)
PARKED_Z = 0.15  # an arm whose tip is higher than this is upright (park / look pose): out of everybody's way
LENS_SEP_M = 0.10  # an arm may enter the lens while the other leaves it, if its target is this far from the other's tip
INSTANT_TOOLS = {"get_scene", "report_infeasible"}
# Every motion tool the server serves (robomcp.server.tools), plus wait. A hand-kept copy here once lacked weigh,
# grip_handle, pull, release and rake, so dialog / dag / central_critique refused the weights, drawer and rake cells.
MOVE_TOOLS = {*MOTION_TOOLS, "wait"}

# ------------------------------------------------------------------------------------------------- geometry


def reaches(arm: str, p) -> bool:
    """Whether an arm reaches the point (x, y): its ring, within the angle the base turns to."""
    bx, by = ARM_BASES[arm]
    d = math.atan2(p[1] - by, p[0] - bx) - ARM_FACING[arm]
    return REACH[0] <= math.dist(p[:2], (bx, by)) <= REACH[1] and abs(math.atan2(math.sin(d), math.cos(d))) <= REACH_BEARING


def zone(p) -> str:
    """'lens' (both arms reach it), 'a' / 'b' (only that one), or 'none'."""
    who = [a for a in ARM_BASES if reaches(a, p)]
    return "lens" if len(who) > 1 else who[0] if who else "none"


def target(tool: str, args: dict, scene: dict) -> tuple[float, float] | None:
    """Where on the table a skill sends the arm, from the observation; None if it does not go anywhere new."""
    objs = {o["name"]: o["position"] for o in scene.get("objects", [])}
    if tool in ("pick", "place_on"):
        p = objs.get(str(args.get("object_name")))
        return (p[0], p[1]) if p else None
    if tool in ("place_at", "move_to") and "x" in args and "y" in args:
        return float(args["x"]), float(args["y"])
    if tool == "place_in_tray":
        trays = trays_in(scene)
        t = trays.get(args.get("tray") or "") or next(iter(trays.values()), None)
        return (t["position"][0], t["position"][1]) if t else None
    if tool == "grip_handle":
        d = scene.get("drawers", {}).get(str(args.get("drawer")))
        return (d["handle"][0], d["handle"][1]) if d else None
    # rake reaches past the arm's ring on purpose; pull is a displacement; weigh / release stay where the arm is
    return None


def arm_zone(scene: dict, arm: str) -> str:
    """Where the arm is now, from its observed tip: 'parked' (upright), 'lens', or its own side."""
    tip = scene.get("grippers", {}).get(arm, {}).get("position")
    if tip is None or tip[2] > PARKED_Z:
        return "parked"
    return "lens" if zone(tip) == "lens" else arm


def holding(scene: dict, arm: str) -> bool:
    return bool(scene.get("grippers", {}).get(arm, {}).get("holding"))


def facts(scene: dict) -> str:
    """Who reaches what, and what each arm is doing: computed in code, for the model to plan with."""
    def who(p) -> str:
        z = zone(p)
        return {"lens": "两台都够得到（共享区）", "a": "只有 a 够得到", "b": "只有 b 够得到", "none": "两台都够不到"}[z]

    rows = [f"{o['name']} ({o['position'][0]:.3f}, {o['position'][1]:.3f}){'，在箱子里' if o.get('in_tray') else ''}："
            f"{who(o['position'])}" for o in scene.get("objects", [])]
    rows += [f"{n}（容器）({t['position'][0]:.3f}, {t['position'][1]:.3f})：{who(t['position'])}"
             for n, t in trays_in(scene).items()]
    zones = {"parked": "收起", "lens": "在共享区", "a": "在 a 那边", "b": "在 b 那边"}
    rows += [f"臂 {a}：{zones[arm_zone(scene, a)]}，{'夹着东西' if holding(scene, a) else '空手'}"
             for a in scene.get("grippers", {})]
    return "\n".join(rows)


def check_action(arm: str, tool: str, args: dict, scene: dict) -> str | None:
    """A reason the action cannot work, from geometry and proprioception; None if it may run."""
    if arm not in ARM_BASES:
        return f"没有臂 {arm!r}"
    if tool in INSTANT_TOOLS or tool not in MOVE_TOOLS:
        return None if tool in INSTANT_TOOLS | MOVE_TOOLS else f"没有技能 {tool!r}"
    if tool == "pick" and holding(scene, arm):
        return f"{arm} 已经夹着东西，先放下"
    if tool in ("place_in_tray", "place_at", "place_on") and not holding(scene, arm):
        return f"{arm} 手里没有东西"
    p = target(tool, args, scene)
    if tool in ("pick", "place_on") and p is None:
        return f"场景里看不到 {args.get('object_name')}"
    if p is not None and not reaches(arm, p):
        return f"{arm} 够不到 ({p[0]:.3f}, {p[1]:.3f})"
    return None


def lens_conflict(actions: list[tuple[str, str, dict]], scene: dict) -> str | None:
    """The lens is one arm's at a time: two arms sent into it at once, or one sent in while the other stays there."""
    into: dict[str, tuple[float, float]] = {}
    for arm, tool, args in actions:
        if (p := target(tool, args, scene)) is not None and zone(p) == "lens":
            into[arm] = p
    if len(into) > 1:
        return "两台臂同时进共享区：一台先做，另一台等下一轮"
    for arm, p in into.items():
        other = next(a for a in ARM_BASES if a != arm)
        if arm_zone(scene, other) != "lens":
            continue
        tip = scene["grippers"][other]["position"]
        leaving = any(a == other and t not in ("park", *INSTANT_TOOLS) and (q := target(t, g, scene)) is not None
                      and zone(q) != "lens" for a, t, g in actions)
        if not leaving or math.dist(p, tip[:2]) < LENS_SEP_M:
            return f"{other} 还在共享区：先让 {other} 离开（park），{arm} 下一轮再进去"
    return None


# ------------------------------------------------------------------------------------------------ execution


def actions_of(raw) -> list[tuple[str, str, dict]]:
    """[{arm, tool, args}] from a model → (arm, tool, args), dropping malformed entries."""
    out = []
    for a in raw if isinstance(raw, list) else []:
        if isinstance(a, dict) and isinstance(a.get("tool"), str):
            out.append((str(a.get("arm", "a")), a["tool"], dict(a.get("args") or {})))
    return out


def action_line(arm: str, tool: str, args: dict) -> str:
    inner = ", ".join(f"{k}={v}" for k, v in args.items() if k != "arm")
    return f"{arm}:{tool}({inner})"


async def execute(h: Harness, robot, res: RunResult, actions: list[tuple[str, str, dict]]) -> list[dict]:
    """Run one wave: instant calls first, then the skills, together (run_parallel) when there are several. Returns
    one {ok, error, message} per action, in order."""
    out: list[dict | None] = [None] * len(actions)
    skills = []
    for i, (arm, tool, args) in enumerate(actions):
        if tool in INSTANT_TOOLS:
            d = parse_json(await h._call(robot, res, tool, {**args, "arm": arm}, by="executor"))
            out[i] = {"ok": d.get("ok", True), "error": d.get("error"), "message": d.get("message", "")}
            res.tool_calls += 1
        else:
            skills.append(i)
    if len(skills) == 1:
        arm, tool, args = actions[skills[0]]
        d = parse_json(await h._call(robot, res, tool, {**args, "arm": arm}, by="executor"))
        out[skills[0]] = {"ok": bool(d.get("ok")), "error": d.get("error"), "message": d.get("message", "")}
        res.tool_calls += 1
    elif skills:
        texts = await h._parallel(robot, res, [(actions[i][1], {**actions[i][2], "arm": actions[i][0]}) for i in skills])
        res.tool_calls += len(skills)
        for i, text in zip(skills, texts):
            d = parse_json(text)
            out[i] = {"ok": bool(d.get("ok")), "error": d.get("error"), "message": d.get("message", "")}
    return [o or {"ok": False, "error": "not_run", "message": ""} for o in out]


async def read_scene(h: Harness, robot, res: RunResult) -> dict:
    d = parse_json(await h._call(robot, res, "get_scene", {}))
    return d.get("scene", d) if isinstance(d, dict) else {}


@dataclass
class History:
    """State-action history (HMAS-2): what was done and what came of it, one line per wave; no transcripts."""

    lines: list[str] = field(default_factory=list)

    def add(self, actions: list[tuple[str, str, dict]], results: list[dict]) -> None:
        self.lines.append("；".join(f"{action_line(a, t, g)} -> {'ok' if r['ok'] else r['error']}"
                                   for (a, t, g), r in zip(actions, results)))

    def text(self, last: int = 12) -> str:
        if not self.lines:
            return "（还没有动作）"
        start = max(0, len(self.lines) - last)
        return "\n".join(f"第{start + i + 1}轮：{s}" for i, s in enumerate(self.lines[start:]))
