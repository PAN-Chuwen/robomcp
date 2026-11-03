"""classic: one executor loop. Before it, the plugins' before_loop (planning may end the run); after it, their
after_loop (verify may send the executor back with a fresh turn budget). bare, verify, plan, closed_loop,
orchestrator, dsh and central are all this skeleton with different plugins."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.loop import tool_loop
from robomcp.agent.prompts import EXECUTOR_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult


async def solve_classic(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    run = h._run
    notes = "".join(p.note for p in run.plugins)
    messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + notes)},
                {"role": "user", "content": f"任务：{goal}"}]
    for p in run.plugins:
        if await p.before_loop(run, messages) is not None:
            return
    while True:
        res.final_text = await tool_loop(run, messages, tools, run.plugins)
        again = None
        for p in run.plugins:
            if again := await p.after_loop(run):
                break
        if not again:
            return
        messages.append({"role": "user", "content": again})
