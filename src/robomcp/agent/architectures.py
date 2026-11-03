"""Three harness architectures beyond the classic single executor (docs/roadmap.md, D3).

- closed_loop (Inner Monologue / ReAct): one executor, but the harness keeps a world state from every
  observation, checks each skill in code, feeds back what changed, and looks again before accepting "done".
- hierarchical (LERa, MALLVi, CoPAL): a planner writes subtasks with postconditions the harness can check;
  an executor does one subtask at a time; after each, the harness checks the postcondition and, on failure,
  a reflector names the cause and picks retry / replan / infeasible. Only the rest of the plan is redone.
- orchestrator (Gemini Robotics-ER style): one agent that calls the robot and "thinking tools": a planner,
  a verifier that sees facts (scene, reports, failure codes), and a vision check of the camera image. It
  decides itself when to spend those calls.
- code (CodeAct, Code-as-Monitor, Act-Observe-Rewrite): the model writes one program against the skills, with
  its own checks; the harness runs it, shows what happened and the scene, and the model rewrites the rest.
- dsh (DeepSeek Harness, github.com/deepseek-ai/deepseek-harness, 2026): one executor inside a goal that stays
  active until the model marks it complete or blocked (continuation rounds), a todo list replaced whole on each
  write, delegation to fresh-context subagents, and compaction of old tool results before each request.
- world_model (TAMP-style): the model parses the order into a goal and constraints once; the harness keeps a world
  model (seen objects, items the order needs but nobody has seen, constraints) and acts through macros with checked
  effects (pack, clear, unpack, search under a cover, report). policy "code" picks each macro by fixed rules and asks
  the model only what needs judgement (what could hide an item, what to do when the rules run out); policy "llm"
  asks the model for every step over the same world model and macros.

Each solver is `async (harness, robot, tools, goal, scene, res) -> None`, like Harness._solve, and leaves
`res.final_text` set. Robot calls go through `harness._call`, so step numbers keep matching the episode log.
Model-facing prompts (executors, planners, the reflector, world_model's order / cover / policy questions) go through
`harness._with_memory`, which appends learned lessons when the config has them; verifiers judge from facts and do not.
"""

from __future__ import annotations

import base64
import builtins
import json
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult

def _parse(text: str) -> dict:
    from robomcp.agent.harness import _json

    try:
        return _json(text)
    except json.JSONDecodeError:
        return {}


def _scene_of(out: str) -> dict | None:
    d = _parse(out)
    scene = d.get("scene", d)
    return scene if isinstance(scene, dict) and "objects" in scene else None


def _brief(scene: dict) -> str:
    """One line per object: what an executor needs, without the full JSON."""
    rows = [f"{o['name']}: {'箱中' if o['in_tray'] else '被夹着' if o.get('lifted') else '桌上'} "
            f"({o['position'][0]:.3f}, {o['position'][1]:.3f})" for o in scene["objects"]]
    held = scene.get("gripper", {}).get("holding")
    return "；".join(rows) + f"；夹爪{'夹着东西' if held else '空'}"


# ---------------------------------------------------------------------------------------------- closed loop

@dataclass
class WorldState:
    """The harness's belief: last seen state of every object, with the step it was seen at."""

    seen: dict[str, dict] = field(default_factory=dict)  # name -> {"in_tray", "position", "step"}

    def update(self, scene: dict, step: int) -> list[str]:
        """Merge an observation; return what changed since the previous belief, in words."""
        changes = []
        for o in scene["objects"]:
            prev = self.seen.get(o["name"])
            if prev is None:
                changes.append(f"newly seen: {o['name']}")
            elif prev["in_tray"] != o["in_tray"]:
                changes.append(f"{o['name']} {'entered the tray' if o['in_tray'] else 'left the tray'}")
            elif max(abs(a - b) for a, b in zip(prev["position"][:2], o["position"][:2])) > 0.02:
                changes.append(f"{o['name']} moved {100 * max(abs(a - b) for a, b in zip(prev['position'][:2], o['position'][:2])):.0f} cm")
            self.seen[o["name"]] = {"in_tray": o["in_tray"], "position": o["position"], "step": step}
        return changes

    def summary(self, now: int) -> str:
        parts = [f"{n}{'(箱中)' if s['in_tray'] else ''}@{now - s['step']}步前" for n, s in sorted(self.seen.items())]
        return "，".join(parts)


CLOSED_LOOP_NOTE = """
harness 会在每个工具结果后面附上：[检测]（技能是否真的达到了效果，由代码判断）、[变化]（和你上次看到的相比什么变了）、
[状态]（每个物体最后一次被看到是几步之前）。相信 [检测] 和 [变化]，不要只看 ok。"""


async def solve_closed_loop(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    from robomcp.agent.harness import EXECUTOR_PROMPT

    world = WorldState()
    first = _scene_of(scene)
    if first:
        world.update(first, res.robot_steps - 1)
    last_pick: dict[str, str | None] = {"name": None}
    reobserved = {"n": 0}

    def on_result(name: str, args: dict, out: str) -> str:
        notes = []
        d, sc = _parse(out), _scene_of(out)
        if name == "pick":
            last_pick["name"] = args.get("object_name")
            if d.get("ok") and sc and not sc["gripper"]["holding"]:
                notes.append(f"[检测] pick 报告成功，但夹爪是空的：{last_pick['name']} 没有被夹住")
        if name == "place_in_tray" and d.get("ok") and sc and last_pick["name"]:
            item = next((o for o in sc["objects"] if o["name"] == last_pick["name"]), None)
            if item is None:
                notes.append(f"[检测] 放下后相机看不到 {last_pick['name']}，用 get_scene 确认它在哪")
            elif not item["in_tray"]:
                notes.append(f"[检测] place_in_tray 报告成功，但 {last_pick['name']} 不在箱子里")
        if sc:
            changed = world.update(sc, res.robot_steps - 1)
            if changed:
                notes.append("[变化] " + "；".join(changed))
        notes.append("[状态] " + world.summary(res.robot_steps))
        return "\n" + "\n".join(notes)

    async def on_done() -> str | None:
        # Before accepting "done", look again: anything can have changed since the last tool result.
        if reobserved["n"] >= 2:
            return None
        reobserved["n"] += 1
        out = await h._call(robot, res, "get_scene", {})
        sc = _scene_of(out)
        changed = world.update(sc, res.robot_steps - 1) if sc else []
        h._log(res, "reobserve", round=reobserved["n"], changes=changed)
        if not changed:
            return None
        return (f"完成前复查发现变化：{'；'.join(changed)}。最新场景：{_brief(sc) if sc else out}\n"
                "如果任务确实已经完成，简短确认；否则继续操作。")

    messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + CLOSED_LOOP_NOTE)},
                {"role": "user", "content": f"任务：{goal}"}]
    res.final_text = await h._executor(robot, tools, messages, res, on_result=on_result, on_done=on_done)


# --------------------------------------------------------------------------------------------- hierarchical

PLANNER_B = """你是装箱/桌面机械臂任务的规划者。根据任务和当前场景写出子任务，每个子任务都带完成后应满足的条件。
只输出 JSON：
{"infeasible": [{"item": "物体或要求", "reason": "为什么做不到"}],
 "subtasks": [{"goal": "一句话子任务，比如 把 red_cube 放进箱子",
               "expect": {"in_tray": ["完成后必须在箱子里的物体"], "not_in_tray": ["完成后必须不在箱子里的物体"],
                          "upright": ["必须一直立着、不能被碰倒的物体"]}}]}
规则：expect 是累积的（写到这一步为止所有应满足的条件）；物体名用场景里的名字；
场景是相机看到的：看不到的物体不一定不存在，可能被别的东西盖住或挡住。订单要的物体看不到时，如果场景里有东西可能盖住它
（比如倒扣的杯子），先安排一个子任务把那个东西拿开再找；没有任何东西能藏住它、或者要求自相矛盾的，才放进 infeasible。
订单说不能碰倒的东西写进 upright。不确定能不能做到的，先放进 subtasks 试。"""

REFLECTOR_PROMPT = """你是机械臂任务的反思者。一个子任务没有达到预期条件。根据事实判断原因并选择下一步。
只输出 JSON：{"cause": "perception|blocked|unreachable|grasp|moved_by_someone|wrong_plan|other",
"action": "retry|replan|infeasible", "advice": "给执行者的一句话建议", "item": "做不到时是哪个物体"}
retry：同一个子任务再做一次（带上 advice）；replan：剩下的计划要改；infeasible：这个物体确实做不到（比如反复抓不起来、够不到）。"""

SUB_EXECUTOR_NOTE = """
你只负责当前这个子任务，做完就停下，用一句话说明结果。不要做其他子任务。"""


UPRIGHT_DROP_M = 0.01  # observed centre this much below where it was first seen: knocked over (a 7 cm box: 4 cm)


def _missing(expect: dict, scene: dict | None, first: dict | None = None) -> list[str]:
    """Postconditions the observation does not satisfy. `upright` compares each object's observed height with the
    first observation (`first`): perception does not report orientation, but a box on its side sits lower."""
    if scene is None:
        return ["scene read failed"]
    in_tray = {o["name"] for o in scene["objects"] if o["in_tray"]}
    visible = {o["name"] for o in scene["objects"]}
    out = [f"{n} not in the tray" + (" (not visible to the camera)" if n not in visible else "")
           for n in expect.get("in_tray", []) if n not in in_tray]
    out += [f"{n} still in the tray" for n in expect.get("not_in_tray", []) if n in in_tray]
    z0 = {o["name"]: o["position"][2] for o in (first or {}).get("objects", [])}
    z = {o["name"]: o["position"][2] for o in scene["objects"]}
    # Not for packed items: the tote's walls hide part of a can, and its estimated height drops 12 mm in there.
    out += [f"{n} knocked over" for n in expect.get("upright", [])
            if n in z and n in z0 and n not in in_tray and z[n] < z0[n] - UPRIGHT_DROP_M]
    return out


async def solve_hierarchical(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    from robomcp.agent.harness import EXECUTOR_PROMPT

    def plan(current: str, done: list[str]) -> dict:
        done_note = f"\n已经完成的子任务：{'；'.join(done)}" if done else ""
        msg = h.llm.chat([{"role": "system", "content": h._with_memory(PLANNER_B)},
                          {"role": "user", "content": f"任务：{goal}{done_note}\n当前场景：{current}"}])
        p = _parse(msg.content or "")
        return {"infeasible": p.get("infeasible") or [], "subtasks": p.get("subtasks") or []}

    first = _scene_of(scene)
    p = plan(scene, [])
    res.planner = p
    h._log(res, "plan", plan=p)
    infeasible = list(p["infeasible"])
    queue, done, replans = list(p["subtasks"]), [], 0
    final_expect: dict = {}
    seen = {o["name"] for o in (first or {}).get("objects", [])}
    while queue:
        sub = queue.pop(0)
        expect = sub.get("expect") or {}
        advice, attempts = "", 0
        while True:
            h._log(res, "subtask", goal=sub.get("goal"), expect=expect, attempt=attempts + 1)
            current = await h._call(robot, res, "get_scene", {})
            messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE)},
                        {"role": "user", "content": f"总任务：{goal}\n当前子任务：{sub.get('goal')}\n"
                         f"完成后应满足：{json.dumps(expect, ensure_ascii=False)}\n{advice}\n当前场景：{current}"}]
            await h._executor(robot, tools, messages, res, max_turns=8)
            after = await h._call(robot, res, "get_scene", {})
            missing = _missing(expect, _scene_of(after), first)
            h._log(res, "check", goal=sub.get("goal"), passed=not missing, missing=missing)
            if not missing:
                done.append(str(sub.get("goal")))
                final_expect = expect
                # New information, new plan: a subtask that uncovered an object (a cup lifted off a cube) leaves
                # the planner's queue blind to it, since the plan was written before anyone could see it.
                visible = {o["name"] for o in (_scene_of(after) or {}).get("objects", [])}
                revealed = sorted(visible - seen)
                seen |= visible
                if revealed and replans < 2:
                    replans += 1
                    h._log(res, "reobserve", round=replans, changes=[f"newly seen: {n}" for n in revealed])
                    p = plan(after, done)
                    h._log(res, "plan", plan=p, replan=replans)
                    infeasible = [i for i in infeasible if i.get("item") not in revealed]
                    infeasible += [i for i in p["infeasible"] if i not in infeasible]
                    queue = list(p["subtasks"])
                break
            attempts += 1
            recent = [f"第{s}步 {t}: {c}" for s, t, c in res.failures[-6:]]
            msg = h.llm.chat([{"role": "system", "content": h._with_memory(REFLECTOR_PROMPT)},
                              {"role": "user", "content": f"子任务：{sub.get('goal')}\n预期：{json.dumps(expect, ensure_ascii=False)}\n"
                               f"没满足的条件：{'；'.join(missing)}\n最近的失败码：{'；'.join(recent) or '无'}\n"
                               f"子任务前的场景：{current}\n子任务后的场景：{after}"}])
            verdict = _parse(msg.content or "") or {"action": "retry", "advice": "", "cause": "other"}
            h._log(res, "reflect", verdict=verdict, attempt=attempts)
            action = verdict.get("action")
            if action == "infeasible" or attempts >= 3:
                infeasible.append({"item": verdict.get("item") or sub.get("goal"),
                                   "reason": f"{verdict.get('cause', 'other')}: {'；'.join(missing)}"})
                break
            if action == "replan" and replans < 2:
                replans += 1
                p = plan(after, done)
                h._log(res, "plan", plan=p, replan=replans)
                infeasible += [i for i in p["infeasible"] if i not in infeasible]
                queue = list(p["subtasks"])
                break
            advice = f"上一次没有成功（{'；'.join(missing)}）。建议：{verdict.get('advice', '')}"
        # A subtask that passed can be undone later (a co-worker, a knock): the loop re-checks at the end.
    if final_expect:
        after = await h._call(robot, res, "get_scene", {})
        missing = _missing(final_expect, _scene_of(after), first)
        h._log(res, "check", goal="final check", passed=not missing, missing=missing)
        if missing:
            messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE)},
                        {"role": "user", "content": f"总任务：{goal}\n最终检查没通过：{'；'.join(missing)}。"
                         f"把场景恢复到应满足的条件：{json.dumps(final_expect, ensure_ascii=False)}\n当前场景：{after}"}]
            await h._executor(robot, tools, messages, res, max_turns=8)
    if infeasible:
        reason = "；".join(f"{i.get('item')}: {i.get('reason')}" for i in infeasible)
        await h._call(robot, res, "report_infeasible", {"reason": reason})
    res.final_text = f"subtasks done: {'; '.join(done) or 'none'}" + (f"; infeasible: {res.reported}" if infeasible else "")


# --------------------------------------------------------------------------------------------- orchestrator

ORCHESTRATOR_NOTE = """
除了机器人工具，你还有三个"思考工具"，它们不动机器人，但要花额外的模型调用：
- consult_planner(question)：请规划者针对当前场景给出步骤或建议（任务复杂、或者失败后不知道怎么办时用）。
- verify(condition)：请独立的校验者核对一个条件，比如"箱子里只有红色和绿色方块"。校验者会看最新场景、上报记录和失败码。
- inspect_image(question)：把相机画面交给视觉模型回答一个问题（坐标解释不了的情况时用，比如物体是不是倒了、卡在箱壁上）。
简单的订单直接做；多物品订单在宣布完成前至少 verify 一次；失败两次以上先想清楚原因再继续。"""

THINK_TOOLS = [
    {"type": "function", "function": {"name": "consult_planner", "description": "Ask the planner for steps or advice.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {"name": "verify", "description": "Have an independent verifier check a condition against the latest scene, reports and failure codes.",
     "parameters": {"type": "object", "properties": {"condition": {"type": "string"}}, "required": ["condition"]}}},
    {"type": "function", "function": {"name": "inspect_image", "description": "Ask a vision model a question about the current top camera image.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]

VERIFIER_FACTS_PROMPT = """你是独立校验者。只根据给出的事实判断条件是否成立，不相信任何人的说法。
只输出 JSON：{"passed": true/false, "reason": "一句话"}"""


async def solve_orchestrator(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    from robomcp.agent.harness import EXECUTOR_PROMPT, PLANNER_PROMPT

    async def consult_planner(args: dict) -> str:
        res.think_calls += 1
        current = await h._call(robot, res, "get_scene", {})
        msg = h.llm.chat([{"role": "system", "content": h._with_memory(PLANNER_PROMPT)},
                          {"role": "user", "content": f"任务：{goal}\n问题：{args.get('question', '')}\n当前场景：{current}"}])
        h._log(res, "think", tool="consult_planner", question=args.get("question"), answer=msg.content)
        return msg.content or ""

    async def verify(args: dict) -> str:
        res.think_calls += 1
        res.verifier_rounds += 1
        current = await h._call(robot, res, "get_scene", {})
        facts = (f"条件：{args.get('condition', '')}\n最新场景：{current}\n"
                 f"已上报的不可行原因：{res.reported or '无'}\n"
                 f"失败记录：{'；'.join(f'第{s}步 {t}: {c}' for s, t, c in res.failures) or '无'}")
        msg = h.llm.chat([{"role": "system", "content": VERIFIER_FACTS_PROMPT}, {"role": "user", "content": facts}])
        verdict = _parse(msg.content or "") or {"passed": False, "reason": "verifier output unparsable"}
        h._log(res, "verify", verdict=verdict, condition=args.get("condition"))
        return json.dumps(verdict, ensure_ascii=False)

    async def inspect_image(args: dict) -> str:
        res.think_calls += 1
        result = await h._call(robot, res, "look", {"camera": "top"}, raw=True)
        image = next((c for c in result.content if getattr(c, "type", "") == "image"), None)
        if image is None:
            return "没有拿到相机画面"
        data = image.data if isinstance(image.data, str) else base64.b64encode(image.data).decode()
        mime = getattr(image, "mime_type", None) or "image/png"  # MCP SDK v2 fields are snake_case
        msg = h.llm.chat([{"role": "user", "content": [
            {"type": "text", "text": f"这是机械臂工作台的俯视相机画面。问题：{args.get('question', '')}"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]}])
        h._log(res, "think", tool="inspect_image", question=args.get("question"), answer=msg.content)
        return msg.content or ""

    handlers = {"consult_planner": consult_planner, "verify": verify, "inspect_image": inspect_image}
    messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + ORCHESTRATOR_NOTE)},
                {"role": "user", "content": f"任务：{goal}\n当前场景：{scene}"}]
    res.final_text = await h._executor(robot, tools + THINK_TOOLS, messages, res, max_turns=h.max_turns + 10,
                                       handlers=handlers)


# ------------------------------------------------------------------------------------------------------ code

CODE_PROMPT = """你控制一台桌面机械臂（MuJoCo 仿真），坐标单位是米。写一段 Python 程序完成任务，harness 会执行它。
可用的函数（都要 await，都返回 dict）：
- await get_scene()：{"objects": [{"name", "position": [x, y, z], "in_tray", ...}], "tray": {...}, "gripper": {"holding": bool}}。
  相机看不到的物体（被挡住、被盖住）不在 objects 里。
- await pick(name) / await place_in_tray() / await place_at(x, y) / await go_home()：返回 {"ok", "error", "message", "scene"}；
  ok=false 时 error 是失败码：grasp_missed、blocked（被别的东西挡住）、not_detected（相机没看到）、dropped、unreachable、
  unknown_object、tray_full、gate_blocked。
- await report_infeasible(reason)：任务或其中一部分做不到时上报原因。
- log(text)：记一行说明，执行后你能看到。
可以用 math、len、range、min、max、sorted 等基本内置函数；不能 import，不能读写文件。
程序要自己检查返回值和场景（比如放完以后 get_scene 确认物体在箱子里），失败时根据失败码换办法，同一个动作不要重试超过两次。
只输出一个 ```python 代码块，里面定义 async def main()。"""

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
                d = _parse(out)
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


# ------------------------------------------------------------------------------------------------------- dsh

DSH_NOTE = """
你在一个"目标"里工作：目标一直是 active，直到你调用 goal_update 把它标成 complete（做完了）或 blocked（做不到）。
另外三个工具不动机器人：
- todo_write(todos)：用一个完整列表替换你的待办，每项 {"content", "status": "pending|in_progress|completed"}。
  多步订单先写待办，做完一项就整体更新一次。
- delegate(task)：把一个独立的小任务交给一个新的子 agent。它没有你的上下文，只有任务描述和当前场景；返回它的结果。
- goal_update(phase, message)：phase 是 complete 或 blocked；blocked 时 message 写清楚做不到什么、为什么。"""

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


async def solve_dsh(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    from robomcp.agent.harness import EXECUTOR_PROMPT

    state = {"phase": "active", "rounds": 0, "todos": []}

    async def todo_write(args: dict) -> str:
        state["todos"] = list(args.get("todos") or [])
        h._log(res, "todo", todos=state["todos"])
        return "\n".join(f"[{t.get('status')}] {t.get('content')}" for t in state["todos"]) or "(empty)"

    async def delegate(args: dict) -> str:
        task = str(args.get("task", ""))
        current = await h._call(robot, res, "get_scene", {})
        h._log(res, "delegate", task=task, phase="start")
        sub = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE)},
               {"role": "user", "content": f"任务：{task}\n当前场景：{current}"}]
        out = await h._executor(robot, tools, sub, res, max_turns=8)
        h._log(res, "delegate", task=task, phase="end", result=out)
        return out

    async def goal_update(args: dict) -> str:
        phase, message = args.get("phase"), str(args.get("message", ""))
        if phase not in ("complete", "blocked"):
            return "phase 只能是 complete 或 blocked"
        state["phase"] = phase
        h._log(res, "goal", phase=phase, message=message, round=state["rounds"])
        if phase == "blocked":  # a blocked goal is the harness's report: infeasible orders count only when reported
            await h._call(robot, res, "report_infeasible", {"reason": message})
        return f"goal {phase}"

    async def on_done() -> str | None:
        if state["phase"] != "active" or state["rounds"] >= MAX_GOAL_ROUNDS:
            return None
        state["rounds"] += 1
        h._log(res, "goal", phase="active", round=state["rounds"])
        return (f"目标还没有标记完成（继续第 {state['rounds']}/{MAX_GOAL_ROUNDS} 轮）。目标：{goal}\n"
                "继续工作；做完了调用 goal_update(phase=complete)，做不到调用 goal_update(phase=blocked)。")

    def on_step(messages: list[dict]) -> None:
        tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        shrunk = 0
        for i in tool_idx[:-KEEP_TOOL_RESULTS]:
            content = messages[i]["content"]
            if len(content) > SHRUNK_CHARS + 40 and not content.endswith("[compacted]"):
                messages[i] = {**messages[i], "content": content[:SHRUNK_CHARS] + " …[compacted]"}
                shrunk += 1
        if shrunk:
            h._log(res, "compaction", shrunk=shrunk, kept=KEEP_TOOL_RESULTS)

    handlers = {"todo_write": todo_write, "delegate": delegate, "goal_update": goal_update}
    messages = [{"role": "system", "content": h._with_memory(EXECUTOR_PROMPT + DSH_NOTE)},
                {"role": "user", "content": f"目标：{goal}\n当前场景：{scene}"}]
    final = await h._executor(robot, tools + DSH_TOOLS, messages, res, max_turns=h.max_turns + 10,
                              on_done=on_done, handlers=handlers, on_step=on_step)
    res.final_text = f"goal {state['phase']} after {state['rounds']} continuation rounds: {final}"


# ------------------------------------------------------------------------------------------------ world model

ORDER_PROMPT = """把机械臂装箱订单解析成目标和约束。只输出 JSON：
{"pack": ["必须装进箱子的物体名"], "keep_out": ["必须不在箱子里的物体名"], "upright": ["不能碰倒的物体名"]}
物体名用场景里的名字（比如 red_cube）。订单要的东西如果场景里看不到，按场景里的命名方式写出它的名字（比如 蓝色方块 → blue_cube），
照样放进 pack：它可能被盖住了。订单说"别的东西不要装"时，场景里其余物体都放进 keep_out。"""

COVER_PROMPT = """订单要的物体 {item} 在相机画面里看不到。下面是相机看到的物体（名字、位置、是否在箱子里）。
哪些物体可能盖住或挡住了它（比如倒扣的杯子、盒子）？按可能性从高到低排列，没有就给空列表。只输出 JSON：{{"covers": ["物体名"]}}
{scene}"""

POLICY_PROMPT = """你控制一台装箱机械臂的下一步。harness 维护世界模型并执行宏动作，每个宏的效果都由代码检查：
- pack(x)：抓起 x 放进箱子；- clear(x)：把 x 挪到桌上的空地（给别的东西让路）；- unpack(x)：把 x 从箱子里拿出来放到桌上；
- search(x)：拿开 x，看它下面有没有东西；- report(x)：上报 x 做不到（说明原因）；- done：目标和约束都满足了。
只输出 JSON：{"action": "pack|clear|unpack|search|report|done", "object": "物体名", "reason": "一句话"}"""

MAX_WM_ACTIONS = 16
NEAR_M = 0.06  # objects this close to a blocked target are what the jaw ran into (a box behind an item stands 3.5 cm)


@dataclass
class Belief:
    """The harness's world model: last observation of each object, items the order needs that were never seen,
    covers already searched, and what was given up (reported) with why."""

    seen: dict[str, dict] = field(default_factory=dict)  # name -> {"position", "in_tray", "step"}
    first_z: dict[str, float] = field(default_factory=dict)
    searched: set[str] = field(default_factory=set)
    covers: dict[str, list[str]] = field(default_factory=dict)  # hidden item -> candidate covers, best first
    given_up: dict[str, str] = field(default_factory=dict)
    tries: dict[str, int] = field(default_factory=dict)
    tray: dict = field(default_factory=dict)
    visible: set[str] = field(default_factory=set)

    def update(self, scene: dict, step: int) -> None:
        self.tray = scene.get("tray", self.tray)
        self.holding = bool(scene.get("gripper", {}).get("holding"))
        self.visible = {o["name"] for o in scene["objects"]}
        for o in scene["objects"]:
            self.seen[o["name"]] = {"position": o["position"], "in_tray": o["in_tray"], "step": step}
            self.first_z.setdefault(o["name"], o["position"][2])

    def in_tray(self, name: str) -> bool:
        return name in self.visible and self.seen[name]["in_tray"]

    def knocked_over(self, name: str) -> bool:
        v = self.seen.get(name)
        return (name in self.visible and v is not None and not v["in_tray"]
                and v["position"][2] < self.first_z[name] - UPRIGHT_DROP_M)

    holding: bool = False

    def free_spots(self) -> list[tuple[float, float]]:
        """Table spots 6 cm from everything seen, outside the tote, emptiest first; put_down moves on to the next one
        when a spot is out of reach ((0.30, -0.16) came back unreachable). Every seen position counts, the moved object's
        own too: a cover's old spot is where the item it hid still stands, unseen (a cup set down 3 cm from the cube
        it had covered blocked the cube's pick). Emptiest first, not nearest the base: things set down near the work
        area got in the way again (a box moved aside and knocked over later)."""
        tx, ty = (self.tray.get("position") or (0.12, 0.2, 0))[:2]
        half = (self.tray.get("size_m") or 0.144) / 2 + 0.03
        pts = [v["position"][:2] for v in self.seen.values()]
        clearance = {(x, y): min((math.dist((x, y), p) for p in pts), default=1.0)
                     for x in (0.15, 0.18, 0.21, 0.24, 0.27, 0.30) for y in (-0.18, -0.14, -0.10, -0.06, -0.02, 0.02, 0.06)
                     if not (abs(x - tx) < half and abs(y - ty) < half) and 0.14 <= math.hypot(x, y) <= 0.32}
        return sorted((q for q, c in clearance.items() if c > 0.06), key=lambda q: -clearance[q])

    def summary(self, goal: dict) -> str:
        rows = [f"{n}: {'箱中' if v['in_tray'] else '桌上'} ({v['position'][0]:.3f}, {v['position'][1]:.3f})"
                f"{'' if n in self.visible else ' [现在看不到]'}{' [倒了]' if self.knocked_over(n) else ''}"
                for n, v in sorted(self.seen.items())]
        unseen = [n for n in goal["pack"] if n not in self.seen]
        return ("世界模型：" + "；".join(rows) + f"\n订单要但从没看到过：{unseen or '无'}；已经拿开看过：{sorted(self.searched) or '无'}"
                f"；已放弃：{self.given_up or '无'}\n目标：装进箱子 {goal['pack']}；不能在箱子里 {goal['keep_out']}；"
                f"不能碰倒 {goal['upright']}")


async def solve_world_model(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    belief = Belief()

    def observe(out: str) -> dict | None:
        sc = _scene_of(out)
        if sc:
            belief.update(sc, res.robot_steps - 1)
        return sc

    observe(scene)
    msg = h.llm.chat([{"role": "system", "content": h._with_memory(ORDER_PROMPT)},
                      {"role": "user", "content": f"订单：{goal}\n场景：{_brief(_scene_of(scene) or {'objects': []})}"}])
    parsed = _parse(msg.content or "")
    order = {k: [str(n) for n in (parsed.get(k) or []) if isinstance(n, str)] for k in ("pack", "keep_out", "upright")}
    order["keep_out"] = [n for n in order["keep_out"] if n not in order["pack"]]
    h._log(res, "order", order=order)

    async def act(name: str, args: dict) -> dict:
        out = await h._call(robot, res, name, args, by="executor")
        res.tool_calls += 1
        observe(out)
        return _parse(out)

    async def look() -> None:
        observe(await h._call(robot, res, "get_scene", {}))

    async def put_down() -> str | None:
        """Set the held object on the first free spot that works; a failed place leaves it in the gripper, and every
        pick after that failed with already_holding (kitting-hard fix_tote: 3 / 4 lost this way)."""
        err = "no_free_spot"
        for x, y in belief.free_spots()[:3]:
            r = await act("place_at", {"x": x, "y": y})
            if r.get("ok"):
                return None
            err = r.get("error") or "unknown"
            if err not in ("unreachable", "gate_blocked", "blocked"):
                break
        return err

    async def move_aside(x: str) -> str | None:
        """pick x and put it on a free spot; the failure code, or None."""
        r = await act("pick", {"object_name": x})
        if not r.get("ok"):
            return r.get("error") or "unknown"
        return await put_down()

    async def run_macro(action: str, x: str, reason: str = "") -> str | None:
        """Execute one macro; returns its failure code (None when its effect holds in the next observation)."""
        if action == "pack":
            r = await act("pick", {"object_name": x})
            err = None if r.get("ok") else (r.get("error") or "unknown")
            if err is None:
                r = await act("place_in_tray", {})
                err = None if r.get("ok") else (r.get("error") or "unknown")
            await look()  # after a failure too: the skill's own scene is taken with the arm in the camera's view
            if err is None and not belief.in_tray(x):
                err = "not_in_tray_after"
        elif action in ("clear", "unpack", "search"):
            err = await move_aside(x)
            if action == "search":
                belief.searched.add(x)
            await look()
            if err is None and action == "unpack" and belief.in_tray(x):
                err = "still_in_tray"
        elif action == "report":
            belief.given_up[x] = reason or "given up"
            err = None
        else:
            err = "unknown_action"
        if err and err != "unknown_action":
            belief.tries[x] = belief.tries.get(x, 0) + 1
        h._log(res, "action", action=action, object=x, error=err, reason=reason or None)
        return err

    def covers_for(item: str) -> list[str]:
        if item not in belief.covers:
            sc = {"objects": [{"name": n, "position": v["position"], "in_tray": v["in_tray"]}
                              for n, v in belief.seen.items() if n in belief.visible]}
            question = COVER_PROMPT.format(item=item, scene=_brief(sc))
            m = h.llm.chat([{"role": "user", "content": h._with_memory(question)}])
            cands = [c for c in (_parse(m.content or "").get("covers") or []) if c in belief.visible and c != item]
            belief.covers[item] = cands
            h._log(res, "hypothesis", item=item, covers=cands)
        return [c for c in belief.covers[item] if c not in belief.searched]

    def next_by_rules(last: tuple[str, str, str | None] | None) -> tuple[str, str, str]:
        for x in order["keep_out"]:
            if belief.in_tray(x) and x not in belief.given_up:
                return ("unpack", x, "the order keeps it out of the tote") if belief.tries.get(x, 0) < 2 else \
                       ("report", x, f"could not take {x} out of the tote")
        for x in order["pack"]:
            if belief.in_tray(x) or x in belief.given_up:
                continue
            if x not in belief.visible:
                todo = covers_for(x)
                return ("search", todo[0], f"{x} may be under it") if todo else \
                       ("report", x, f"{x} not seen, nothing left that could hide it")
            if last and last[1] == x and last[2] == "blocked":
                tx, ty = belief.seen[x]["position"][:2]
                near = sorted((math.dist((tx, ty), v["position"][:2]), n) for n, v in belief.seen.items()
                              if n != x and n in belief.visible and not v["in_tray"] and n not in order["pack"])
                if near and near[0][0] < NEAR_M and belief.tries.get(near[0][1], 0) < 2:
                    return "clear", near[0][1], f"{near[0][1]} stands {100 * near[0][0]:.1f} cm from {x}: in the jaw's way"
            if belief.tries.get(x, 0) >= 3:
                return "report", x, f"{x} failed 3 times"
            return "pack", x, "on the order"
        return "done", "", "goal and constraints hold"

    def next_by_model(last: tuple[str, str, str | None] | None) -> tuple[str, str, str]:
        note = f"\n上一步：{last[0]}({last[1]}) -> {last[2] or 'ok'}" if last else ""
        m = h.llm.chat([{"role": "system", "content": h._with_memory(POLICY_PROMPT)},
                        {"role": "user", "content": f"订单：{goal}\n{belief.summary(order)}{note}"}])
        d = _parse(m.content or "")
        return str(d.get("action", "done")), str(d.get("object", "")), str(d.get("reason", ""))

    policy = next_by_model if h.config.get("policy") == "llm" else next_by_rules
    last = None
    for _ in range(MAX_WM_ACTIONS):
        if belief.holding:  # whatever a failed macro left in the gripper goes down before anything else
            err = await put_down()
            await look()
            h._log(res, "action", action="put_down", object="", error=err, reason="the gripper still held something")
            if belief.holding:
                break
        action, x, reason = policy(last)
        if action == "done":
            break
        if action != "report" and x not in belief.seen:
            h._log(res, "action", action=action, object=x, error="unknown_object", reason=reason)
            last = (action, x, "unknown_object")
            continue
        last = (action, x, await run_macro(action, x, reason))
    await look()
    broken = [n for n in order["upright"] if belief.knocked_over(n)]
    missing = [n for n in order["pack"] if not belief.in_tray(n) and n not in belief.given_up]
    h._log(res, "check", goal="final check", passed=not broken and not missing,
           missing=[f"{n} not in the tray" for n in missing] + [f"{n} knocked over" for n in broken])
    if belief.given_up:
        await h._call(robot, res, "report_infeasible",
                      {"reason": "；".join(f"{n}: {why}" for n, why in belief.given_up.items())})
    res.final_text = (f"packed {[n for n in order['pack'] if belief.in_tray(n)]}"
                      + (f"; reported {sorted(belief.given_up)}" if belief.given_up else "")
                      + (f"; knocked over {broken}" if broken else ""))


SOLVERS = {"closed_loop": solve_closed_loop, "hierarchical": solve_hierarchical, "orchestrator": solve_orchestrator,
           "code": solve_code, "dsh": solve_dsh, "world_model": solve_world_model}
