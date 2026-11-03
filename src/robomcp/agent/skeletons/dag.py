"""dag (DAG-Plan): one planner call writes a dependency graph of actions; code dispatches ready nodes to idle arms in
waves (one arm in the lens at a time, reach checked), and replans after failures. No tool loop."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from robomcp.agent.coordination import (INSTANT_TOOLS, LENS_SEP_M, MOVE_TOOLS, action_line, arm_zone, check_action,
                                        execute, facts, read_scene, target, zone)
from robomcp.agent.observation import parse_json
from robomcp.agent.prompts import DAG_PLANNER

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult

MAX_WAVES = 60  # dag: dispatch waves per episode
MAX_REPLANS = 2  # dag: new graphs after failures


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


def graph(plan: dict, prefix: str, arms: list[str]) -> tuple[list[Node], list[str]]:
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


def wave_of(nodes: list[Node], arms: list[str], scene: dict) -> tuple[list[tuple[str, str, dict, Node | None]],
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
    current = parse_json(scene)

    def plan(note: str = "") -> dict:
        msg = h.llm.chat([{"role": "system", "content": DAG_PLANNER},
                          {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}{note}"}])
        return parse_json(msg.content or "")

    p = plan()
    nodes, notes = graph(p, "", arms)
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
        batch, refused = wave_of(nodes, arms, current)
        failure = None
        if refused:
            n, why = refused[0]
            n.status, failure = "failed", f"{n.id} {action_line(n.arm, n.tool, n.args)} 没有执行：{why}"
            h._log(res, "node", id=n.id, status="refused", reason=why)
        elif not batch:
            failure = "没有可以执行的节点（依赖成环或等不到）"
        else:
            actions = [(a, t, g) for a, t, g, _ in batch]
            h._log(res, "wave", wave=wave + 1, actions=[action_line(*a) for a in actions],
                   nodes=[n.id if n else "auto_park" for *_, n in batch])
            results = await execute(h, robot, res, actions)
            for (_, _, _, n), r in zip(batch, results):
                if n is None:
                    continue
                if r["ok"]:
                    n.status = "done"
                else:
                    n.status = "failed"
                    failure = failure or f"{n.id} {action_line(n.arm, n.tool, n.args)} 失败：{r['error']} {r['message']}"
                h._log(res, "node", id=n.id, status=n.status, error=r["error"])
            current = await read_scene(h, robot, res)
        if failure is None:
            continue
        if replans >= MAX_REPLANS:
            res.final_text = f"stopped: {failure}"
            return
        replans += 1
        current = await read_scene(h, robot, res)
        done = [action_line(n.arm, n.tool, n.args) for n in nodes if n.status == "done"]
        p = plan(f"\n已经做完的节点：{done or '无'}\n失败：{failure}\n请只为剩下的工作写一张新图（从当前场景出发）。")
        nodes = [n for n in nodes if n.status == "done"] + graph(p, f"r{replans}.", arms)[0]
        h._log(res, "dag", nodes=[vars(n) for n in nodes if n.status == "pending"], replan=replans, failure=failure)
        await report(p.get("infeasible") or [])
    res.final_text = "(max waves reached, stopped)"
