"""The executor loop: the only agent in a harness. Call the model, run the tools it asks for, feed the results
back, until it stops calling tools or the turn budget runs out.

Plugins (robomcp.agent.plugins) attach at its hook points, in list order: before_model before every model call,
after_tool after every robot tool result, before_done when the model says it is done (the first plugin that
returns a message sends it back to work). Tools a plugin offers are answered by that plugin, not the robot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from robomcp.server.tools import MOTION_TOOLS

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult
    from robomcp.agent.plugins import Plugin


@dataclass
class Run:
    """One episode as plugins and skeletons see it: the harness, the robot session, the result being built."""

    h: Harness
    robot: Any
    res: RunResult
    goal: str = ""
    scene: str = ""  # the scene at the start, as the model was shown it
    tools: list[dict] = field(default_factory=list)  # the robot tools the model is offered
    plugins: list[Plugin] = field(default_factory=list)  # this run's plugins, in hook order
    _loops: list[dict] = field(default_factory=list)  # per-loop plugin state, innermost loop last

    def loop_state(self, plugin: object) -> dict:
        """State a plugin keeps for the loop running now (a delegate's loop inside the main one has its own)."""
        return self._loops[-1].setdefault(id(plugin), {})

    async def call(self, name: str, args: dict, by: str = "harness") -> str:
        """A robot call, logged with its episode-log step (Harness._call)."""
        return await self.h._call(self.robot, self.res, name, args, by=by)

    def log(self, kind: str, **data: Any) -> None:
        self.h._log(self.res, kind, **data)


async def tool_loop(run: Run, messages: list[dict], tools: list[dict], plugins: list[Plugin],
                    max_turns: int | None = None) -> str:
    """Run the loop on `messages` (changed in place); returns the model's last text."""
    h = run.h
    handled = {n: p for p in plugins for n in p.handled()}
    tools = tools + [t for p in plugins for t in p.tools]
    budget = (max_turns or h.max_turns) + sum(p.extra_turns for p in plugins)
    run._loops.append({})
    try:
        return await _turns(run, messages, tools, plugins, handled, budget)
    finally:
        run._loops.pop()


async def _turns(run: Run, messages: list[dict], tools: list[dict], plugins: list[Plugin],
                 handled: dict[str, Plugin], budget: int) -> str:
    h, res = run.h, run.res
    for _ in range(budget):
        for p in plugins:
            p.before_model(run, messages)
        msg = h.llm_exec.chat(messages, tools)
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            h._log(res, "say", text=msg.content)
            follow_up = None
            for p in plugins:
                if follow_up := await p.before_done(run):
                    break
            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                continue
            return msg.content or ""
        calls = [(c.id, c.function.name, json.loads(c.function.arguments or "{}")) for c in msg.tool_calls]
        i = 0
        while i < len(calls):
            # Several arms: consecutive motion tool calls in one message start together, as one run_parallel.
            j = i
            while (h.arms and len(h.arms) > 1 and j < len(calls) and calls[j][1] in MOTION_TOOLS
                   and calls[j][1] not in handled):
                j += 1
            batch = calls[i:j] if j - i >= 2 else calls[i : i + 1]
            i += len(batch)
            if len(batch) > 1:
                outs = await h._parallel(run.robot, res, [(n, a) for _, n, a in batch])
                res.tool_calls += len(batch)
            elif batch[0][1] in handled:
                outs = [await handled[batch[0][1]].handle(run, batch[0][1], batch[0][2])]
            else:
                _, name, args = batch[0]
                outs = [await h._call(run.robot, res, name, args, by="executor")]
                res.tool_calls += 1
            for (call_id, name, args), out in zip(batch, outs):
                if name not in handled:
                    for p in plugins:
                        out = p.after_tool(run, name, args, out)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": out})
    return "(max turns reached, stopped)"
