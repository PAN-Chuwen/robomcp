"""reobserve: before the model's "done" is accepted, read the scene again and hand it back (at most twice per loop),
if the model acted since the last look. A closed loop without a second model call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.plugins.base import Plugin

if TYPE_CHECKING:
    from robomcp.agent.loop import Run

MAX_REOBSERVE = 2


class Reobserve(Plugin):
    name = "reobserve"
    in_subloops = True

    def after_tool(self, run: Run, name: str, args: dict, out: str) -> str:
        st = run.loop_state(self)
        st["acted"] = st.get("acted", False) or name not in ("get_scene", "report_infeasible")
        return out

    async def before_done(self, run: Run) -> str | None:
        st = run.loop_state(self)
        if not st.get("acted") or st.get("reobserved", 0) >= MAX_REOBSERVE:
            return None
        # Look again before accepting "done": the last tool result may already be stale.
        scene = await run.call("get_scene", {})
        st["reobserved"], st["acted"] = st.get("reobserved", 0) + 1, False
        run.log("reobserve", round=st["reobserved"])
        return f"完成前复查，最新场景：{scene}\n如果任务确实已经完成，简短确认；否则继续操作。"
