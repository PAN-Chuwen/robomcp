"""code (CodeAct, Code-as-Monitor, Act-Observe-Rewrite): the model writes one program against the tools, with its
own checks; the harness runs it (no imports, a call budget), shows what happened and the scene, and the model
rewrites the rest. No tool loop: tool-loop plugins do not apply."""

from __future__ import annotations

import builtins
import math
import re
from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json
from robomcp.agent.prompts import CODE_PROMPT

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult


# ------------------------------------------------------------------------------------------------------ code

MAX_PROGRAMS = 3
MAX_PROGRAM_CALLS = 40  # robot calls per program: a loop that never ends stops here


class ProgramBudget(RuntimeError):
    pass


SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs", "all", "any", "bool", "dict", "enumerate", "Exception", "float", "int", "isinstance", "KeyError", "len",
    "list", "max", "min", "range", "round", "RuntimeError", "set", "sorted", "str", "sum", "tuple", "ValueError",
    "zip")}


def _code_block(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return m.group(1) if m else None


async def solve_code(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    """Act-observe-rewrite: up to MAX_PROGRAMS programs; each sees what the previous one did and the scene now.

    The program runs in this process with a reduced set of builtins and no imports. That keeps honest mistakes
    out, not a determined attacker: run untrusted models in the worker's container."""
    messages = [{"role": "system", "content": h._with_memory(CODE_PROMPT)},
                {"role": "user", "content": f"任务：{goal}\n当前场景：{scene}"}]
    for attempt in range(1, MAX_PROGRAMS + 1):
        msg = h.llm_exec.chat(messages)
        text = msg.content or ""
        messages.append({"role": "assistant", "content": text})
        code = _code_block(text)
        if code is None:
            if attempt > 1 and "DONE" in text:
                res.final_text = f"programs: {attempt - 1}, done"
                return
            h._log(res, "program", attempt=attempt, code=None, text=text[:300])
            messages.append({"role": "user", "content": "没有找到 ```python 代码块。只输出一个代码块，定义 async def main()。"})
            continue
        h._log(res, "program", attempt=attempt, code=code)
        calls: list[str] = []
        notes: list[str] = []

        def robot_fn(name: str, *params: str):
            async def fn(*args, **kwargs):
                if len(calls) >= MAX_PROGRAM_CALLS:
                    raise ProgramBudget(f"more than {MAX_PROGRAM_CALLS} robot calls in one program")
                payload = {**dict(zip(params, args)), **kwargs}
                out = await h._call(robot, res, name, payload, by="executor")
                res.tool_calls += 1
                d = parse_json(out)
                calls.append(f"{name}({', '.join(f'{v!r}' for v in payload.values())}) -> "
                             + ("scene" if name == "get_scene" else "ok" if d.get("ok") else f"error {d.get('error')}"))
                return d
            return fn

        env = {"__builtins__": SAFE_BUILTINS, "math": math, "log": lambda text: notes.append(str(text)),
               "get_scene": robot_fn("get_scene"), "pick": robot_fn("pick", "object_name"),
               "place_in_tray": robot_fn("place_in_tray"), "place_at": robot_fn("place_at", "x", "y"),
               "go_home": robot_fn("go_home"), "report_infeasible": robot_fn("report_infeasible", "reason")}
        status, error = "finished", None
        try:
            exec(compile(code, f"<program {attempt}>", "exec"), env)
            await env["main"]()
        except Exception as e:  # the model's bug or our budget: both go back to the model as facts
            status, error = "raised", f"{type(e).__name__}: {e}"
        h._log(res, "program_result", attempt=attempt, status=status, error=error, calls=calls, notes=notes)
        after = await h._call(robot, res, "get_scene", {})
        messages.append({"role": "user", "content":
                         f"程序{'正常结束' if status == 'finished' else '抛出异常：' + str(error)}。\n"
                         f"调用记录：{'；'.join(calls) or '无'}\n程序的 log：{'；'.join(notes) or '无'}\n最新场景：{after}\n"
                         "如果任务已经完成（或做不到的部分已经上报），只回答 DONE；否则写一个新程序，只做剩下的部分。"})
    res.final_text = f"programs: {MAX_PROGRAMS} (budget used)"
