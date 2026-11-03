"""The Plugin base class: every hook is optional and does nothing by default."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


class Plugin:
    name = ""
    tools: list[dict] = []  # extra tools offered to the model (OpenAI function format), answered by handle()
    note = ""  # text added to the executor's system prompt (before the lessons)
    extra_turns = 0  # turns added to the loop's budget (tools the plugin answers use turns too)
    in_subloops = False  # also attached to subtask / delegate loops, not only the main one

    def handled(self) -> set[str]:
        """Tool names this plugin answers itself (not robot calls)."""
        return {t["function"]["name"] for t in self.tools}

    async def handle(self, run: Run, name: str, args: dict) -> str:
        raise NotImplementedError(name)

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        return None

    def before_model(self, run: Run, messages: list[dict]) -> None:
        return None

    def after_tool(self, run: Run, name: str, args: dict, out: str) -> str:
        return out

    async def before_done(self, run: Run) -> str | None:
        return None

    async def after_loop(self, run: Run) -> str | None:
        return None
