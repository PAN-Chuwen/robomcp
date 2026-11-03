"""Two-arm coordination harnesses (docs/multi-arm-plan.md, "Coordination harnesses"): how the agents for arms a and b
share the work, the lens (the region both reach) and the lockstep clock.

- central: one LLM with the tools of both arms (`arm` argument); the tool calls of one turn start together
  (`Harness._executor` turns them into one run_parallel), so two arms move on the same ticks.
- central_critique (HMAS-2, 2309.15943): a central planner proposes the next action of each arm; a critic per arm checks
  its share (reach, holding state, lens conflicts) against the state-action history (not transcripts) before anything
  runs; objections go back to the planner, bounded.
- dialog (RoCo, 2307.04738): one LLM per arm and a message board; each round both speak (in turns) before anything
  runs; the harness checks the agreed actions in code (reach, lens) and runs them together; rounds and messages are
  bounded.
- dag (DAG-Plan 2406.09953, LLM+MAP 2503.17309): the LLM writes a dependency graph once (nodes name an arm, or both);
  code dispatches ready nodes to the arms in waves, checks reach and keeps the lens to one arm at a time (parking an
  idle arm that is in the way), and asks for a new graph when a node fails.

Every harness here is one agent group on the lockstep clock: the harness is the single controller, and a wave of two
arms' actions goes out as one run_parallel, so the two motions start on the same step. Geometry comes from code
(reach rings, lens, the arm's observed tip), decisions from the model. Robot calls go through `Harness._call`.
Each solver is `async (harness, robot, tools, goal, scene, res) -> None` and leaves `res.final_text` set.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from robomcp.agent.prompts import CC_CRITIC, CC_PLANNER, CELL_NOTE, DAG_PLANNER, DIALOG_AGENT, EXECUTOR_PROMPT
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
MAX_CRITIQUE = 2  # central_critique: planner revisions per step after critics object
MAX_TALK = 4  # dialog: messages per round (a, b, a, b) before the latest proposals are taken
MAX_WAVES = 60  # dag: dispatch waves per episode
MAX_REPLANS = 2  # dag: new graphs after failures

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


def _trays(scene: dict) -> dict[str, dict]:
    return scene.get("trays") or ({"tray": scene["tray"]} if scene.get("tray") else {})


def target(tool: str, args: dict, scene: dict) -> tuple[float, float] | None:
    """Where on the table a skill sends the arm, from the observation; None if it does not go anywhere new."""
    objs = {o["name"]: o["position"] for o in scene.get("objects", [])}
    if tool in ("pick", "place_on"):
        p = objs.get(str(args.get("object_name")))
        return (p[0], p[1]) if p else None
    if tool in ("place_at", "move_to") and "x" in args and "y" in args:
        return float(args["x"]), float(args["y"])
    if tool == "place_in_tray":
        trays = _trays(scene)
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
             for n, t in _trays(scene).items()]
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


def _parse(text: object) -> dict:
    """The first JSON object in a model reply or a tool result (Harness._call returns text unless raw=True)."""
    from robomcp.agent.harness import _json

    if not isinstance(text, str):
        return {}
    try:
        out = _json(text)
    except json.JSONDecodeError:
        return {}
    return out if isinstance(out, dict) else {}


def _actions(raw) -> list[tuple[str, str, dict]]:
    """[{arm, tool, args}] from a model → (arm, tool, args), dropping malformed entries."""
    out = []
    for a in raw if isinstance(raw, list) else []:
        if isinstance(a, dict) and isinstance(a.get("tool"), str):
            out.append((str(a.get("arm", "a")), a["tool"], dict(a.get("args") or {})))
    return out


def _line(arm: str, tool: str, args: dict) -> str:
    inner = ", ".join(f"{k}={v}" for k, v in args.items() if k != "arm")
    return f"{arm}:{tool}({inner})"


async def execute(h: Harness, robot, res: RunResult, actions: list[tuple[str, str, dict]]) -> list[dict]:
    """Run one wave: instant calls first, then the skills, together (run_parallel) when there are several. Returns
    one {ok, error, message} per action, in order."""
    out: list[dict | None] = [None] * len(actions)
    skills = []
    for i, (arm, tool, args) in enumerate(actions):
        if tool in INSTANT_TOOLS:
            d = _parse(await h._call(robot, res, tool, {**args, "arm": arm}, by="executor"))
            out[i] = {"ok": d.get("ok", True), "error": d.get("error"), "message": d.get("message", "")}
            res.tool_calls += 1
        else:
            skills.append(i)
    if len(skills) == 1:
        arm, tool, args = actions[skills[0]]
        d = _parse(await h._call(robot, res, tool, {**args, "arm": arm}, by="executor"))
        out[skills[0]] = {"ok": bool(d.get("ok")), "error": d.get("error"), "message": d.get("message", "")}
        res.tool_calls += 1
    elif skills:
        texts = await h._parallel(robot, res, [(actions[i][1], {**actions[i][2], "arm": actions[i][0]}) for i in skills])
        res.tool_calls += len(skills)
        for i, text in zip(skills, texts):
            d = _parse(text)
            out[i] = {"ok": bool(d.get("ok")), "error": d.get("error"), "message": d.get("message", "")}
    return [o or {"ok": False, "error": "not_run", "message": ""} for o in out]


async def _scene(h: Harness, robot, res: RunResult) -> dict:
    d = _parse(await h._call(robot, res, "get_scene", {}))
    return d.get("scene", d) if isinstance(d, dict) else {}


@dataclass
class History:
    """State-action history (HMAS-2): what was done and what came of it, one line per wave; no transcripts."""

    lines: list[str] = field(default_factory=list)

    def add(self, actions: list[tuple[str, str, dict]], results: list[dict]) -> None:
        self.lines.append("；".join(f"{_line(a, t, g)} -> {'ok' if r['ok'] else r['error']}"
                                   for (a, t, g), r in zip(actions, results)))

    def text(self, last: int = 12) -> str:
        if not self.lines:
            return "（还没有动作）"
        start = max(0, len(self.lines) - last)
        return "\n".join(f"第{start + i + 1}轮：{s}" for i, s in enumerate(self.lines[start:]))


# ------------------------------------------------------------------------------------------------- central


async def solve_central(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    """One executor for both arms; parallel tool calls in one turn start together (run_parallel)."""
    first = _parse(scene)
    messages = [{"role": "system", "content": EXECUTOR_PROMPT + CELL_NOTE},
                {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(first)}"}]
    res.final_text = await h._executor(robot, tools, messages, res)


# ----------------------------------------------------------------------------------------- central_critique

async def solve_central_critique(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    history = History()
    current = _parse(scene)
    for _ in range(h.max_turns):
        feedback = ""
        proposal: dict = {}
        for attempt in range(MAX_CRITIQUE + 1):
            msg = h.llm.chat([{"role": "system", "content": CC_PLANNER},
                              {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}\n"
                               f"做过的动作和结果：\n{history.text()}{feedback}"}])
            proposal = _parse(msg.content or "")
            actions = _actions(proposal.get("actions"))
            h._log(res, "coord_plan", actions=[_line(*a) for a in actions], done=bool(proposal.get("done")),
                   attempt=attempt + 1)
            if not actions or attempt == MAX_CRITIQUE:
                break
            issues = []
            for arm in dict.fromkeys(a for a, _, _ in actions):
                mine = [_line(*a) for a in actions if a[0] == arm]
                others = [_line(*a) for a in actions if a[0] != arm]
                c = _parse(h.llm.chat([
                    {"role": "system", "content": CC_CRITIC.format(arm=arm)},
                    {"role": "user", "content": f"任务：{goal}\n分给 {arm} 的动作：{mine}\n另一台臂同时的动作：{others or '无'}\n"
                     f"谁够得到什么（代码算的）：\n{facts(current)}\n做过的动作和结果：\n{history.text()}"}]).content or "")
                ok = bool(c.get("ok", True))
                h._log(res, "critique", arm=arm, ok=ok, issue=c.get("issue"))
                if not ok:
                    issues.append(f"{arm} 的检查者：{c.get('issue')}")
            if not issues:
                break
            feedback = "\n上一个方案被否决：" + "；".join(issues) + "。请改一下。"
        actions = _actions(proposal.get("actions"))
        if not actions:
            res.final_text = str(proposal.get("reason") or "done")
            return
        actions = list({a: (a, t, g) for a, t, g in actions}.values())  # one action per arm
        results = await execute(h, robot, res, actions)
        history.add(actions, results)
        current = await _scene(h, robot, res)
    res.final_text = "(max steps reached, stopped)"


# --------------------------------------------------------------------------------------------------- dialog

async def solve_dialog(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    arms = list(h.arms or ["a", "b"])
    board: list[str] = []
    history = History()
    current = _parse(scene)
    for rnd in range(h.max_turns):
        proposals: dict[str, dict] = {}
        for turn in range(MAX_TALK):
            arm = arms[turn % len(arms)]
            other = next(a for a in arms if a != arm)
            msg = h.llm.chat([
                {"role": "system", "content": DIALOG_AGENT.format(arm=arm, other=other)},
                {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}\n"
                 f"做过的动作和结果：\n{history.text()}\n留言板：\n" + ("\n".join(board[-12:]) or "（空）")}])
            d = _parse(msg.content or "")
            proposals[arm] = d
            board.append(f"[{arm}] {d.get('say', '')}")
            h._log(res, "board", arm=arm, round=rnd + 1, say=d.get("say"), action=d.get("action"),
                   agree=bool(d.get("agree")), done=bool(d.get("done")))
            if len(proposals) == len(arms) and d.get("agree"):
                break
        actions = [(arm, p["action"]["tool"], dict(p["action"].get("args") or {})) for arm, p in proposals.items()
                   if isinstance(p.get("action"), dict) and isinstance(p["action"].get("tool"), str)]
        if not actions:
            if all(p.get("done") for p in proposals.values()):
                res.final_text = "；".join(f"{a}: {p.get('say', '')}" for a, p in proposals.items())
                return
            continue
        problems = [f"{a}:{t} 不行：{why}" for a, t, g in actions if (why := check_action(a, t, g, current))]
        if (conflict := lens_conflict(actions, current)) is not None:
            problems.append(conflict)
        if problems:
            board.append("[harness] 这一轮没有执行：" + "；".join(problems))
            h._log(res, "rejected", round=rnd + 1, problems=problems)
            continue
        results = await execute(h, robot, res, actions)
        history.add(actions, results)
        board.append("[harness] 执行了：" + history.lines[-1])
        current = await _scene(h, robot, res)
    res.final_text = "(max rounds reached, stopped)"


# ------------------------------------------------------------------------------------------------------ dag

@dataclass
class Node:
    id: str
    arm: str  # "a", "b" or "both"
    tool: str
    args: dict
    after: list[str]
    status: str = "pending"  # pending | done | failed

    def arms(self, all_arms: list[str]) -> list[str]:
        return list(all_arms) if self.arm == "both" else [self.arm]


def _graph(plan: dict, prefix: str, arms: list[str]) -> tuple[list[Node], list[str]]:
    """Nodes from the model's graph, with ids prefixed per (re)plan; malformed nodes are dropped with a note."""
    nodes, notes, ids = [], [], set()
    for raw in plan.get("nodes") or []:
        if not isinstance(raw, dict) or not isinstance(raw.get("tool"), str):
            notes.append(f"dropped {raw!r}")
            continue
        arm = str(raw.get("arm", ""))
        if arm not in (*arms, "both") or raw["tool"] not in MOVE_TOOLS | INSTANT_TOOLS:
            notes.append(f"dropped {raw.get('id')}: arm {arm!r} / tool {raw['tool']!r}")
            continue
        nid = f"{prefix}{raw.get('id', len(nodes))}"
        ids.add(nid)
        nodes.append(Node(nid, arm, raw["tool"], dict(raw.get("args") or {}),
                          [f"{prefix}{d}" for d in raw.get("after") or []]))
    for n in nodes:
        n.after = [d for d in n.after if d in ids]  # a dependency on a node that does not exist is no dependency
    return nodes, notes


def _wave(nodes: list[Node], arms: list[str], scene: dict) -> tuple[list[tuple[str, str, dict, Node | None]],
                                                                    list[tuple[Node, str]]]:
    """Pick the next wave: ready nodes in graph order, one per arm, the lens to one arm (an arm in the way that the
    wave does not move out is parked first, and the entering node waits a wave). Also returns nodes that fail the
    code checks (reach, holding) before anything runs."""
    done = {n.id for n in nodes if n.status == "done"}
    claimed: dict[str, tuple[str, str, dict, Node | None]] = {}
    refused: list[tuple[Node, str]] = []
    for n in nodes:
        if n.status != "pending" or not all(d in done for d in n.after):
            continue
        who = n.arms(arms)
        if any(a in claimed for a in who):
            continue
        why = next((w for a in who if (w := check_action(a, n.tool, n.args, scene))), None)
        if why:
            refused.append((n, why))
            continue
        p = target(n.tool, n.args, scene)
        if p is not None and zone(p) == "lens" and len(who) == 1:
            other = next(a for a in arms if a != who[0])
            if other in claimed:
                q = target(claimed[other][1], claimed[other][2], scene)
                if q is not None and zone(q) == "lens":
                    continue  # the other arm goes into the lens this wave
            tip = scene.get("grippers", {}).get(other, {}).get("position")
            if arm_zone(scene, other) == "lens" and tip is not None:
                leaving = other in claimed and claimed[other][1] != "park"
                if not leaving or math.dist(p, tip[:2]) < LENS_SEP_M:
                    if other not in claimed:
                        claimed[other] = (other, "park", {}, None)  # out of the way first
                    continue
        for a in who:
            claimed[a] = (a, n.tool, n.args, n)
    return list(claimed.values()), refused


async def solve_dag(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    arms = list(h.arms or ["a", "b"])
    current = _parse(scene)

    def plan(note: str = "") -> dict:
        msg = h.llm.chat([{"role": "system", "content": DAG_PLANNER},
                          {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}{note}"}])
        return _parse(msg.content or "")

    p = plan()
    nodes, notes = _graph(p, "", arms)
    res.planner = p
    h._log(res, "dag", nodes=[vars(n) for n in nodes], notes=notes, replan=0)
    reported = False
    replans = 0

    async def report(items) -> None:
        nonlocal reported
        reasons = [f"{i.get('item')}: {i.get('reason')}" for i in items if isinstance(i, dict)]
        if reasons and not reported:
            reported = True
            await execute(h, robot, res, [(arms[0], "report_infeasible", {"reason": "；".join(reasons)})])

    await report(p.get("infeasible") or [])
    for wave in range(MAX_WAVES):
        pending = [n for n in nodes if n.status == "pending"]
        if not pending:
            res.final_text = f"graph done: {sum(n.status == 'done' for n in nodes)} nodes"
            return
        batch, refused = _wave(nodes, arms, current)
        failure = None
        if refused:
            n, why = refused[0]
            n.status, failure = "failed", f"{n.id} {_line(n.arm, n.tool, n.args)} 没有执行：{why}"
            h._log(res, "node", id=n.id, status="refused", reason=why)
        elif not batch:
            failure = "没有可以执行的节点（依赖成环或等不到）"
        else:
            actions = [(a, t, g) for a, t, g, _ in batch]
            h._log(res, "wave", wave=wave + 1, actions=[_line(*a) for a in actions],
                   nodes=[n.id if n else "auto_park" for *_, n in batch])
            results = await execute(h, robot, res, actions)
            for (_, _, _, n), r in zip(batch, results):
                if n is None:
                    continue
                if r["ok"]:
                    n.status = "done"
                else:
                    n.status = "failed"
                    failure = failure or f"{n.id} {_line(n.arm, n.tool, n.args)} 失败：{r['error']} {r['message']}"
                h._log(res, "node", id=n.id, status=n.status, error=r["error"])
            current = await _scene(h, robot, res)
        if failure is None:
            continue
        if replans >= MAX_REPLANS:
            res.final_text = f"stopped: {failure}"
            return
        replans += 1
        current = await _scene(h, robot, res)
        done = [_line(n.arm, n.tool, n.args) for n in nodes if n.status == "done"]
        p = plan(f"\n已经做完的节点：{done or '无'}\n失败：{failure}\n请只为剩下的工作写一张新图（从当前场景出发）。")
        nodes = [n for n in nodes if n.status == "done"] + _graph(p, f"r{replans}.", arms)[0]
        h._log(res, "dag", nodes=[vars(n) for n in nodes if n.status == "pending"], replan=replans, failure=failure)
        await report(p.get("infeasible") or [])
    res.final_text = "(max waves reached, stopped)"


SOLVERS = {"central": solve_central, "central_critique": solve_central_critique, "dialog": solve_dialog,
           "dag": solve_dag}
