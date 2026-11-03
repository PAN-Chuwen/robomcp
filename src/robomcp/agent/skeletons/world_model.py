"""world_model (TAMP-style): the model parses the order into a goal and constraints once; the harness keeps a world
model (seen objects, items the order needs but nobody has seen, constraints) and acts through macros with checked
effects (pack, clear, unpack, search under a cover, report). policy "code" picks each macro by fixed rules and asks
the model only what needs judgement (what could hide an item, what to do when the rules run out); policy "llm" asks
the model for every step over the same world model and macros. No tool loop: tool-loop plugins do not apply."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from robomcp.agent.observation import UPRIGHT_DROP_M, brief, parse_json, scene_of
from robomcp.agent.prompts import COVER_PROMPT, ORDER_PROMPT, POLICY_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult


# ------------------------------------------------------------------------------------------------ world model

MAX_WM_ACTIONS = 16
NEAR_M = 0.06  # objects this close to a blocked target are what the jaw ran into (a box behind an item stands 3.5 cm)


@dataclass
class Belief:
    """The harness's world model: last observation of each object, items the order needs that were never seen,
    covers already searched, and what was given up (reported) with why."""

    seen: dict[str, dict] = field(default_factory=dict)  # name -> {"position", "in_tray", "step"}
    first_z: dict[str, float] = field(default_factory=dict)
    searched: set[str] = field(default_factory=set)
    covers: dict[str, list[str]] = field(default_factory=dict)  # hidden item -> candidate covers, best first
    given_up: dict[str, str] = field(default_factory=dict)
    tries: dict[str, int] = field(default_factory=dict)
    tray: dict = field(default_factory=dict)
    visible: set[str] = field(default_factory=set)

    def update(self, scene: dict, step: int) -> None:
        self.tray = scene.get("tray", self.tray)
        self.holding = bool(scene.get("gripper", {}).get("holding"))
        self.visible = {o["name"] for o in scene["objects"]}
        for o in scene["objects"]:
            self.seen[o["name"]] = {"position": o["position"], "in_tray": o["in_tray"], "step": step}
            self.first_z.setdefault(o["name"], o["position"][2])

    def in_tray(self, name: str) -> bool:
        return name in self.visible and self.seen[name]["in_tray"]

    def knocked_over(self, name: str) -> bool:
        v = self.seen.get(name)
        return (name in self.visible and v is not None and not v["in_tray"]
                and v["position"][2] < self.first_z[name] - UPRIGHT_DROP_M)

    holding: bool = False

    def free_spots(self) -> list[tuple[float, float]]:
        """Table spots 6 cm from everything seen, outside the tote, emptiest first; put_down moves on to the next one
        when a spot is out of reach ((0.30, -0.16) came back unreachable). Every seen position counts, the moved object's
        own too: a cover's old spot is where the item it hid still stands, unseen (a cup set down 3 cm from the cube
        it had covered blocked the cube's pick). Emptiest first, not nearest the base: things set down near the work
        area got in the way again (a box moved aside and knocked over later)."""
        tx, ty = (self.tray.get("position") or (0.12, 0.2, 0))[:2]
        half = (self.tray.get("size_m") or 0.144) / 2 + 0.03
        pts = [v["position"][:2] for v in self.seen.values()]
        clearance = {(x, y): min((math.dist((x, y), p) for p in pts), default=1.0)
                     for x in (0.15, 0.18, 0.21, 0.24, 0.27, 0.30) for y in (-0.18, -0.14, -0.10, -0.06, -0.02, 0.02, 0.06)
                     if not (abs(x - tx) < half and abs(y - ty) < half) and 0.14 <= math.hypot(x, y) <= 0.32}
        return sorted((q for q, c in clearance.items() if c > 0.06), key=lambda q: -clearance[q])

    def summary(self, goal: dict) -> str:
        rows = [f"{n}: {'箱中' if v['in_tray'] else '桌上'} ({v['position'][0]:.3f}, {v['position'][1]:.3f})"
                f"{'' if n in self.visible else ' [现在看不到]'}{' [倒了]' if self.knocked_over(n) else ''}"
                for n, v in sorted(self.seen.items())]
        unseen = [n for n in goal["pack"] if n not in self.seen]
        return ("世界模型：" + "；".join(rows) + f"\n订单要但从没看到过：{unseen or '无'}；已经拿开看过：{sorted(self.searched) or '无'}"
                f"；已放弃：{self.given_up or '无'}\n目标：装进箱子 {goal['pack']}；不能在箱子里 {goal['keep_out']}；"
                f"不能碰倒 {goal['upright']}")


async def solve_world_model(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    belief = Belief()

    def observe(out: str) -> dict | None:
        sc = scene_of(out)
        if sc:
            belief.update(sc, res.robot_steps - 1)
        return sc

    observe(scene)
    msg = h.llm.chat([{"role": "system", "content": h._with_memory(ORDER_PROMPT)},
                      {"role": "user", "content": f"订单：{goal}\n场景：{brief(scene_of(scene) or {'objects': []})}"}])
    parsed = parse_json(msg.content or "")
    order = {k: [str(n) for n in (parsed.get(k) or []) if isinstance(n, str)] for k in ("pack", "keep_out", "upright")}
    order["keep_out"] = [n for n in order["keep_out"] if n not in order["pack"]]
    h._log(res, "order", order=order)

    async def act(name: str, args: dict) -> dict:
        out = await h._call(robot, res, name, args, by="executor")
        res.tool_calls += 1
        observe(out)
        return parse_json(out)

    async def look() -> None:
        observe(await h._call(robot, res, "get_scene", {}))

    async def put_down() -> str | None:
        """Set the held object on the first free spot that works; a failed place leaves it in the gripper, and every
        pick after that failed with already_holding (kitting-hard fix_tote: 3 / 4 lost this way)."""
        err = "no_free_spot"
        for x, y in belief.free_spots()[:3]:
            r = await act("place_at", {"x": x, "y": y})
            if r.get("ok"):
                return None
            err = r.get("error") or "unknown"
            if err not in ("unreachable", "gate_blocked", "blocked"):
                break
        return err

    async def move_aside(x: str) -> str | None:
        """pick x and put it on a free spot; the failure code, or None."""
        r = await act("pick", {"object_name": x})
        if not r.get("ok"):
            return r.get("error") or "unknown"
        return await put_down()

    async def run_macro(action: str, x: str, reason: str = "") -> str | None:
        """Execute one macro; returns its failure code (None when its effect holds in the next observation)."""
        if action == "pack":
            r = await act("pick", {"object_name": x})
            err = None if r.get("ok") else (r.get("error") or "unknown")
            if err is None:
                r = await act("place_in_tray", {})
                err = None if r.get("ok") else (r.get("error") or "unknown")
            await look()  # after a failure too: the skill's own scene is taken with the arm in the camera's view
            if err is None and not belief.in_tray(x):
                err = "not_in_tray_after"
        elif action in ("clear", "unpack", "search"):
            err = await move_aside(x)
            if action == "search":
                belief.searched.add(x)
            await look()
            if err is None and action == "unpack" and belief.in_tray(x):
                err = "still_in_tray"
        elif action == "report":
            belief.given_up[x] = reason or "given up"
            err = None
        else:
            err = "unknown_action"
        if err and err != "unknown_action":
            belief.tries[x] = belief.tries.get(x, 0) + 1
        h._log(res, "action", action=action, object=x, error=err, reason=reason or None)
        return err

    def covers_for(item: str) -> list[str]:
        if item not in belief.covers:
            sc = {"objects": [{"name": n, "position": v["position"], "in_tray": v["in_tray"]}
                              for n, v in belief.seen.items() if n in belief.visible]}
            question = COVER_PROMPT.format(item=item, scene=brief(sc))
            m = h.llm.chat([{"role": "user", "content": h._with_memory(question)}])
            cands = [c for c in (parse_json(m.content or "").get("covers") or []) if c in belief.visible and c != item]
            belief.covers[item] = cands
            h._log(res, "hypothesis", item=item, covers=cands)
        return [c for c in belief.covers[item] if c not in belief.searched]

    def next_by_rules(last: tuple[str, str, str | None] | None) -> tuple[str, str, str]:
        for x in order["keep_out"]:
            if belief.in_tray(x) and x not in belief.given_up:
                return ("unpack", x, "the order keeps it out of the tote") if belief.tries.get(x, 0) < 2 else \
                       ("report", x, f"could not take {x} out of the tote")
        for x in order["pack"]:
            if belief.in_tray(x) or x in belief.given_up:
                continue
            if x not in belief.visible:
                todo = covers_for(x)
                return ("search", todo[0], f"{x} may be under it") if todo else \
                       ("report", x, f"{x} not seen, nothing left that could hide it")
            if last and last[1] == x and last[2] == "blocked":
                tx, ty = belief.seen[x]["position"][:2]
                near = sorted((math.dist((tx, ty), v["position"][:2]), n) for n, v in belief.seen.items()
                              if n != x and n in belief.visible and not v["in_tray"] and n not in order["pack"])
                if near and near[0][0] < NEAR_M and belief.tries.get(near[0][1], 0) < 2:
                    return "clear", near[0][1], f"{near[0][1]} stands {100 * near[0][0]:.1f} cm from {x}: in the jaw's way"
            if belief.tries.get(x, 0) >= 3:
                return "report", x, f"{x} failed 3 times"
            return "pack", x, "on the order"
        return "done", "", "goal and constraints hold"

    def next_by_model(last: tuple[str, str, str | None] | None) -> tuple[str, str, str]:
        note = f"\n上一步：{last[0]}({last[1]}) -> {last[2] or 'ok'}" if last else ""
        m = h.llm.chat([{"role": "system", "content": h._with_memory(POLICY_PROMPT)},
                        {"role": "user", "content": f"订单：{goal}\n{belief.summary(order)}{note}"}])
        d = parse_json(m.content or "")
        return str(d.get("action", "done")), str(d.get("object", "")), str(d.get("reason", ""))

    policy = next_by_model if h.config.get("policy") == "llm" else next_by_rules
    last = None
    for _ in range(MAX_WM_ACTIONS):
        if belief.holding:  # whatever a failed macro left in the gripper goes down before anything else
            err = await put_down()
            await look()
            h._log(res, "action", action="put_down", object="", error=err, reason="the gripper still held something")
            if belief.holding:
                break
        action, x, reason = policy(last)
        if action == "done":
            break
        if action != "report" and x not in belief.seen:
            h._log(res, "action", action=action, object=x, error="unknown_object", reason=reason)
            last = (action, x, "unknown_object")
            continue
        last = (action, x, await run_macro(action, x, reason))
    await look()
    broken = [n for n in order["upright"] if belief.knocked_over(n)]
    missing = [n for n in order["pack"] if not belief.in_tray(n) and n not in belief.given_up]
    h._log(res, "check", goal="final check", passed=not broken and not missing,
           missing=[f"{n} not in the tray" for n in missing] + [f"{n} knocked over" for n in broken])
    if belief.given_up:
        await h._call(robot, res, "report_infeasible",
                      {"reason": "；".join(f"{n}: {why}" for n, why in belief.given_up.items())})
    res.final_text = (f"packed {[n for n in order['pack'] if belief.in_tray(n)]}"
                      + (f"; reported {sorted(belief.given_up)}" if belief.given_up else "")
                      + (f"; knocked over {broken}" if broken else ""))
