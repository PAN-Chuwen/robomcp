"""recovery = "guided": after a failed tool call, append what its failure code usually calls for."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import RECOVERY_HINTS

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


class Recovery(Plugin):
    name = "recovery"
    in_subloops = True

    def after_tool(self, run: Run, name: str, args: dict, out: str) -> str:
        try:
            code = json.loads(out).get("error")
        except (json.JSONDecodeError, AttributeError):
            return out
        return f"{out}\n提示：{RECOVERY_HINTS[code]}" if code in RECOVERY_HINTS else out
