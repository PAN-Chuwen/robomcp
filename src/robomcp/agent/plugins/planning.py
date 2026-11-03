"""planning = "upfront": before the loop, one model call (no tools) writes the steps; they reach the executor as text
appended to its first message. An infeasible verdict is reported by the harness and ends the run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import PLANNER_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


class Planning(Plugin):
    name = "planning"

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        h, res = run.h, run.res
        msg = h.llm.chat([
            {"role": "system", "content": h._with_memory(PLANNER_PROMPT)},
            {"role": "user", "content": f"任务：{run.goal}\n当前场景：{run.scene}"},
        ])
        plan = parse_json(msg.content or "") or {"feasible": True, "reason": "planner output unparsable", "steps": []}
        res.planner = plan
        run.log("plan", plan=plan)
        if not plan.get("feasible", True):
            res.final_text = f"planner: infeasible — {plan.get('reason')}"
            # The planner's refusal is the harness's report: infeasible orders only count when reported.
            await run.call("report_infeasible", {"reason": str(plan.get("reason"))})
            return res.final_text
        messages[-1]["content"] += "\n计划步骤：" + "；".join(plan.get("steps", []))
        return None
