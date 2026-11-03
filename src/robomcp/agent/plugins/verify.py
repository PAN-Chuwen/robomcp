"""verification = "end": when the loop ends, a separate model call (no tools, no lessons: it judges from facts)
compares the scene before and after; a failed verdict sends the executor back with the reason (at most
Harness.max_verify verdicts)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import VERIFIER_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.loop import Run


class Verify(Plugin):
    name = "verify"

    def __init__(self) -> None:
        self.rounds = 0

    async def after_loop(self, run: Run) -> str | None:
        h, res = run.h, run.res
        if self.rounds >= h.max_verify:
            return None
        self.rounds += 1
        after = await run.call("get_scene", {})
        # Facts beside the scenes: a part of an order explained in prose but never reported is not done.
        facts = (f"\n已上报的不可行原因（report_infeasible）：{res.reported or '无'}"
                 f"\n失败记录：{'；'.join(f'第{s}步 {t}: {c}' for s, t, c in res.failures) or '无'}")
        msg = h.llm.chat([
            {"role": "system", "content": VERIFIER_PROMPT},
            {"role": "user", "content": f"任务：{run.goal}\n执行者的说法：{res.final_text}\n执行前的场景：{run.scene}"
                                        f"\n执行后的场景：{after}{facts}"},
        ])
        verdict = parse_json(msg.content or "") or {"passed": False, "reason": "verifier output unparsable"}
        res.verifier_rounds += 1
        run.log("verify", verdict=verdict)
        if verdict.get("passed"):
            self.rounds = h.max_verify  # accepted: no further verdicts
            return None
        return f"校验未通过：{verdict.get('reason')}。请根据最新场景继续完成任务。"
