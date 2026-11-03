"""Thinking tools (preset orchestrator): the executor may call a planner, an independent verifier and a vision
model as tools. Each is one model call answered by the harness, not the robot; the executor decides when."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json
from robomcp.agent.plugins.base import Plugin
from robomcp.agent.prompts import ORCHESTRATOR_NOTE, PLANNER_PROMPT, VERIFIER_FACTS_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.loop import Run

THINK_TOOLS = [
    {"type": "function", "function": {"name": "consult_planner", "description": "Ask the planner for steps or advice.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {"name": "verify", "description": "Have an independent verifier check a condition against the latest scene, reports and failure codes.",
     "parameters": {"type": "object", "properties": {"condition": {"type": "string"}}, "required": ["condition"]}}},
    {"type": "function", "function": {"name": "inspect_image", "description": "Ask a vision model a question about the current top camera image.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]


class ThinkingTools(Plugin):
    name = "thinking_tools"
    tools = THINK_TOOLS
    note = ORCHESTRATOR_NOTE
    extra_turns = 10  # the thinking calls use turns too

    async def before_loop(self, run: Run, messages: list[dict]) -> str | None:
        messages[-1]["content"] = f"任务：{run.goal}\n当前场景：{run.scene}"
        return None

    async def handle(self, run: Run, name: str, args: dict) -> str:
        return await getattr(self, name)(run, args)

    async def consult_planner(self, run: Run, args: dict) -> str:
        h, res = run.h, run.res
        res.think_calls += 1
        current = await run.call("get_scene", {})
        msg = h.llm.chat([{"role": "system", "content": h._with_memory(PLANNER_PROMPT)},
                          {"role": "user", "content": f"任务：{run.goal}\n问题：{args.get('question', '')}\n当前场景：{current}"}])
        run.log("think", tool="consult_planner", question=args.get("question"), answer=msg.content)
        return msg.content or ""

    async def verify(self, run: Run, args: dict) -> str:
        h, res = run.h, run.res
        res.think_calls += 1
        res.verifier_rounds += 1
        current = await run.call("get_scene", {})
        facts = (f"条件：{args.get('condition', '')}\n最新场景：{current}\n"
                 f"已上报的不可行原因：{res.reported or '无'}\n"
                 f"失败记录：{'；'.join(f'第{s}步 {t}: {c}' for s, t, c in res.failures) or '无'}")
        msg = h.llm.chat([{"role": "system", "content": VERIFIER_FACTS_PROMPT}, {"role": "user", "content": facts}])
        verdict = parse_json(msg.content or "") or {"passed": False, "reason": "verifier output unparsable"}
        run.log("verify", verdict=verdict, condition=args.get("condition"))
        return json.dumps(verdict, ensure_ascii=False)

    async def inspect_image(self, run: Run, args: dict) -> str:
        h, res = run.h, run.res
        res.think_calls += 1
        result = await h._call(run.robot, res, "look", {"camera": "top"}, raw=True)
        image = next((c for c in result.content if getattr(c, "type", "") == "image"), None)
        if image is None:
            return "没有拿到相机画面"
        data = image.data if isinstance(image.data, str) else base64.b64encode(image.data).decode()
        mime = getattr(image, "mime_type", None) or "image/png"  # MCP SDK v2 fields are snake_case
        msg = h.llm.chat([{"role": "user", "content": [
            {"type": "text", "text": f"这是机械臂工作台的俯视相机画面。问题：{args.get('question', '')}"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]}])
        run.log("think", tool="inspect_image", question=args.get("question"), answer=msg.content)
        return msg.content or ""
