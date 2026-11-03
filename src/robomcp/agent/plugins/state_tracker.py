"""The state tracker (preset closed_loop): code keeps a world state from every observation, checks what the model
cannot see in a tool result (a pick that reported success with an empty gripper, a placement that did not land in
the tray), and before "done" looks again and hands back what changed.

after_tool: annotate each result with [检测] / [变化] / [状态]. before_done: one fresh get_scene (at most twice); only
a change sends the executor back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from robomcp.agent.observation import brief, parse_json, scene_of
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import CLOSED_LOOP_NOTE

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


@dataclass
class WorldState:
    """The harness's belief: last seen state of every object, with the step it was seen at."""

    seen: dict[str, dict] = field(default_factory=dict)  # name -> {"in_tray", "position", "step"}

    def update(self, scene: dict, step: int) -> list[str]:
        """Merge an observation; return what changed since the previous belief, in words."""
        changes = []
        for o in scene["objects"]:
            prev = self.seen.get(o["name"])
            if prev is None:
                changes.append(f"newly seen: {o['name']}")
            elif prev["in_tray"] != o["in_tray"]:
                changes.append(f"{o['name']} {'entered the tray' if o['in_tray'] else 'left the tray'}")
            elif max(abs(a - b) for a, b in zip(prev["position"][:2], o["position"][:2])) > 0.02:
                changes.append(f"{o['name']} moved {100 * max(abs(a - b) for a, b in zip(prev['position'][:2], o['position'][:2])):.0f} cm")
            self.seen[o["name"]] = {"in_tray": o["in_tray"], "position": o["position"], "step": step}
        return changes

    def summary(self, now: int) -> str:
        parts = [f"{n}{'(箱中)' if s['in_tray'] else ''}@{now - s['step']}步前" for n, s in sorted(self.seen.items())]
        return "，".join(parts)


class StateTracker(Plugin):
    name = "state_tracker"
    note = CLOSED_LOOP_NOTE

    def __init__(self) -> None:
        self.world = WorldState()
        self.last_pick: str | None = None
        self.reobserved = 0

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        first = scene_of(run.scene)
        if first:
            self.world.update(first, run.res.robot_steps - 1)
        return None

    def after_tool(self, run: Run, name: str, args: dict, out: str) -> str:
        res, world = run.res, self.world
        notes = []
        d, sc = parse_json(out), scene_of(out)
        if name == "pick":
            self.last_pick = args.get("object_name")
            if d.get("ok") and sc and not sc["gripper"]["holding"]:
                notes.append(f"[检测] pick 报告成功，但夹爪是空的：{self.last_pick} 没有被夹住")
        if name == "place_in_tray" and d.get("ok") and sc and self.last_pick:
            item = next((o for o in sc["objects"] if o["name"] == self.last_pick), None)
            if item is None:
                notes.append(f"[检测] 放下后相机看不到 {self.last_pick}，用 get_scene 确认它在哪")
            elif not item["in_tray"]:
                notes.append(f"[检测] place_in_tray 报告成功，但 {self.last_pick} 不在箱子里")
        if sc:
            changed = world.update(sc, res.robot_steps - 1)
            if changed:
                notes.append("[变化] " + "；".join(changed))
        notes.append("[状态] " + world.summary(res.robot_steps))
        return out + "\n" + "\n".join(notes)

    async def before_done(self, run: Run) -> str | None:
        # Before accepting "done", look again: anything can have changed since the last tool result.
        if self.reobserved >= 2:
            return None
        self.reobserved += 1
        out = await run.call("get_scene", {})
        sc = scene_of(out)
        changed = self.world.update(sc, run.res.robot_steps - 1) if sc else []
        run.log("reobserve", round=self.reobserved, changes=changed)
        if not changed:
            return None
        return (f"完成前复查发现变化：{'；'.join(changed)}。最新场景：{brief(sc) if sc else out}\n"
                "如果任务确实已经完成，简短确认；否则继续操作。")
