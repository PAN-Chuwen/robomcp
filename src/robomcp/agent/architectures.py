"""Three harness architectures beyond the classic single executor (docs/roadmap.md, D3).

- closed_loop (Inner Monologue / ReAct): one executor, but the harness keeps a world state from every
  observation, checks each skill in code, feeds back what changed, and looks again before accepting "done".
- hierarchical (LERa, MALLVi, CoPAL): a planner writes subtasks with postconditions the harness can check;
  an executor does one subtask at a time; after each, the harness checks the postcondition and, on failure,
  a reflector names the cause and picks retry / replan / infeasible. Only the rest of the plan is redone.
- orchestrator (Gemini Robotics-ER style): one agent that calls the robot and "thinking tools": a planner,
  a verifier that sees facts (scene, reports, failure codes), and a vision check of the camera image. It
  decides itself when to spend those calls.

Each solver is `async (harness, robot, tools, goal, scene, res) -> None`, like Harness._solve, and leaves
`res.final_text` set. Robot calls go through `harness._call`, so step numbers keep matching the episode log.
"""

from __future__ import annotations

import base64
import json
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

    messages = [{"role": "system", "content": EXECUTOR_PROMPT + CLOSED_LOOP_NOTE},
                {"role": "user", "content": f"任务：{goal}"}]
    res.final_text = await h._executor(robot, tools, messages, res, on_result=on_result, on_done=on_done)


# --------------------------------------------------------------------------------------------- hierarchical

PLANNER_B = """你是装箱/桌面机械臂任务的规划者。根据任务和当前场景写出子任务，每个子任务都带完成后应满足的条件。
只输出 JSON：
{"infeasible": [{"item": "物体或要求", "reason": "为什么做不到"}],
 "subtasks": [{"goal": "一句话子任务，比如 把 red_cube 放进箱子",
               "expect": {"in_tray": ["完成后必须在箱子里的物体"], "not_in_tray": ["完成后必须不在箱子里的物体"]}}]}
规则：expect 是累积的（写到这一步为止所有应满足的条件）；物体名用场景里的名字；
场景里没有的物体、要求自相矛盾的部分放进 infeasible；不确定能不能做到的，先放进 subtasks 试。"""

REFLECTOR_PROMPT = """你是机械臂任务的反思者。一个子任务没有达到预期条件。根据事实判断原因并选择下一步。
只输出 JSON：{"cause": "perception|blocked|unreachable|grasp|moved_by_someone|wrong_plan|other",
"action": "retry|replan|infeasible", "advice": "给执行者的一句话建议", "item": "做不到时是哪个物体"}
retry：同一个子任务再做一次（带上 advice）；replan：剩下的计划要改；infeasible：这个物体确实做不到（比如反复抓不起来、够不到）。"""

SUB_EXECUTOR_NOTE = """
你只负责当前这个子任务，做完就停下，用一句话说明结果。不要做其他子任务。"""


def _missing(expect: dict, scene: dict | None) -> list[str]:
    """Postconditions the observation does not satisfy."""
    if scene is None:
        return ["scene read failed"]
    in_tray = {o["name"] for o in scene["objects"] if o["in_tray"]}
    visible = {o["name"] for o in scene["objects"]}
    out = [f"{n} not in the tray" + (" (not visible to the camera)" if n not in visible else "")
           for n in expect.get("in_tray", []) if n not in in_tray]
    out += [f"{n} still in the tray" for n in expect.get("not_in_tray", []) if n in in_tray]
    return out


async def solve_hierarchical(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    from robomcp.agent.harness import EXECUTOR_PROMPT

    def plan(current: str, done: list[str]) -> dict:
        done_note = f"\n已经完成的子任务：{'；'.join(done)}" if done else ""
        msg = h.llm.chat([{"role": "system", "content": PLANNER_B},
                          {"role": "user", "content": f"任务：{goal}{done_note}\n当前场景：{current}"}])
        p = _parse(msg.content or "")
        return {"infeasible": p.get("infeasible") or [], "subtasks": p.get("subtasks") or []}

    p = plan(scene, [])
    res.planner = p
    h._log(res, "plan", plan=p)
    infeasible = list(p["infeasible"])
    queue, done, replans = list(p["subtasks"]), [], 0
    final_expect: dict = {}
    while queue:
        sub = queue.pop(0)
        expect = sub.get("expect") or {}
        advice, attempts = "", 0
        while True:
            h._log(res, "subtask", goal=sub.get("goal"), expect=expect, attempt=attempts + 1)
            current = await h._call(robot, res, "get_scene", {})
            messages = [{"role": "system", "content": EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE},
                        {"role": "user", "content": f"总任务：{goal}\n当前子任务：{sub.get('goal')}\n"
                         f"完成后应满足：{json.dumps(expect, ensure_ascii=False)}\n{advice}\n当前场景：{current}"}]
            await h._executor(robot, tools, messages, res, max_turns=8)
            after = await h._call(robot, res, "get_scene", {})
            missing = _missing(expect, _scene_of(after))
            h._log(res, "check", goal=sub.get("goal"), passed=not missing, missing=missing)
            if not missing:
                done.append(str(sub.get("goal")))
                final_expect = expect
                break
            attempts += 1
            recent = [f"第{s}步 {t}: {c}" for s, t, c in res.failures[-6:]]
            msg = h.llm.chat([{"role": "system", "content": REFLECTOR_PROMPT},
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
        missing = _missing(final_expect, _scene_of(after))
        h._log(res, "check", goal="final check", passed=not missing, missing=missing)
        if missing:
            messages = [{"role": "system", "content": EXECUTOR_PROMPT + SUB_EXECUTOR_NOTE},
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
        msg = h.llm.chat([{"role": "system", "content": PLANNER_PROMPT},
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
    messages = [{"role": "system", "content": EXECUTOR_PROMPT + ORCHESTRATOR_NOTE},
                {"role": "user", "content": f"任务：{goal}\n当前场景：{scene}"}]
    res.final_text = await h._executor(robot, tools + THINK_TOOLS, messages, res, max_turns=h.max_turns + 10,
                                       handlers=handlers)


SOLVERS = {"closed_loop": solve_closed_loop, "hierarchical": solve_hierarchical, "orchestrator": solve_orchestrator}
