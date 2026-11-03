"""Two arms, one central executor (preset central): the cell's rules in the system prompt, and the code-computed
facts of which arm reaches what in the first message. Tool calls the model issues together in one message start
together (the loop batches them into one run_parallel)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.coordination import facts
from robomcp.agent.observation import parse_json
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import CELL_NOTE

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


class TwoArm(Plugin):
    name = "two_arm"
    note = CELL_NOTE

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        messages[-1]["content"] = f"任务：{run.goal}\n谁够得到什么（代码算的）：\n{facts(parse_json(run.scene))}"
        return None
