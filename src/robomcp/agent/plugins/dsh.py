"""The DeepSeek-Harness loop shape (preset dsh), as one plugin: a todo list tool, a `delegate` tool that runs a
fresh-context sub-agent, goal rounds (the model must mark the goal complete or blocked; "done" without it sends it
back, at most MAX_GOAL_ROUNDS times), and compaction of old tool results before every model call.

Kept as one plugin because its prompt note describes the four parts together; they could be split into separate
plugins (todo, delegate, goal rounds, compaction) once the note is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.loop import tool_loop
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import DSH_NOTE, EXECUTOR_PROMPT, SUB_EXECUTOR_NOTE

if TYPE_CHECKING:
    from robomcp.agent.loop import Run

DSH_TOOLS = [
    {"type": "function", "function": {"name": "todo_write", "description": "Replace the whole todo list.",
     "parameters": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {
         "content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
         "required": ["content", "status"]}}}, "required": ["todos"]}}},
    {"type": "function", "function": {"name": "delegate", "description": "Run a self-contained task in a fresh subagent.",
     "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}},
    {"type": "function", "function": {"name": "goal_update", "description": "Mark the goal complete or blocked.",
     "parameters": {"type": "object", "properties": {"phase": {"type": "string", "enum": ["complete", "blocked"]},
                                                     "message": {"type": "string"}}, "required": ["phase", "message"]}}},
]
MAX_GOAL_ROUNDS = 3
KEEP_TOOL_RESULTS = 6  # compaction keeps the latest tool results whole and shrinks older ones
SHRUNK_CHARS = 200


class Dsh(Plugin):
    name = "dsh"
    tools = DSH_TOOLS
    note = DSH_NOTE
    extra_turns = 10

    def __init__(self) -> None:
        self.state: dict = {"phase": "active", "rounds": 0, "todos": []}

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        messages[-1]["content"] = f"目标：{run.goal}\n当前场景：{run.scene}"
        return None

    async def handle(self, run: Run, name: str, args: dict) -> str:
        return await getattr(self, name)(run, args)

    async def todo_write(self, run: Run, args: dict) -> str:
        state = self.state
        state["todos"] = list(args.get("todos") or [])
        run.log("todo", todos=state["todos"])
        return "\n".join(f"[{t.get('status')}] {t.get('content')}" for t in state["todos"]) or "(empty)"

    async def delegate(self, run: Run, args: dict) -> str:
        """A sub-agent: a fresh context with only the task and the current scene, its own loop (at most 8 turns),
        with only the plugins meant for sub-loops; its last text goes back to the main loop."""
        h = run.h
        task = str(args.get("task", ""))
        current = await run.call("get_scene", {})
        run.log("delegate", task=task, phase="start")
        sub = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE)},
               {"role": "user", "content": f"任务：{task}\n当前场景：{current}"}]
        out = await tool_loop(run, sub, run.tools, [p for p in run.plugins if p.in_subloops], max_turns=8)
        run.log("delegate", task=task, phase="end", result=out)
        return out

    async def goal_update(self, run: Run, args: dict) -> str:
        state = self.state
        phase, message = args.get("phase"), str(args.get("message", ""))
        if phase not in ("complete", "blocked"):
            return "phase 只能是 complete 或 blocked"
        state["phase"] = phase
        run.log("goal", phase=phase, message=message, round=state["rounds"])
        if phase == "blocked":  # a blocked goal is the harness's report: infeasible orders count only when reported
            await run.call("report_infeasible", {"reason": message})
        return f"goal {phase}"

    async def before_done(self, run: Run) -> str | None:
        state = self.state
        if state["phase"] != "active" or state["rounds"] >= MAX_GOAL_ROUNDS:
            return None
        state["rounds"] += 1
        run.log("goal", phase="active", round=state["rounds"])
        return (f"目标还没有标记完成（继续第 {state['rounds']}/{MAX_GOAL_ROUNDS} 轮）。目标：{run.goal}\n"
                "继续工作；做完了调用 goal_update(phase=complete)，做不到调用 goal_update(phase=blocked)。")

    def before_model(self, run: Run, messages: list[dict]) -> None:
        tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        shrunk = 0
        for i in tool_idx[:-KEEP_TOOL_RESULTS]:
            content = messages[i]["content"]
            if len(content) > SHRUNK_CHARS + 40 and not content.endswith("[compacted]"):
                messages[i] = {**messages[i], "content": content[:SHRUNK_CHARS] + " …[compacted]"}
                shrunk += 1
        if shrunk:
            run.log("compaction", shrunk=shrunk, kept=KEEP_TOOL_RESULTS)

    async def after_loop(self, run: Run) -> str | None:
        run.res.final_text = f"goal {self.state['phase']} after {self.state['rounds']} continuation rounds: {run.res.final_text}"
        return None
