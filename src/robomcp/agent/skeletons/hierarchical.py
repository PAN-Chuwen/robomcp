"""hierarchical (LERa, MALLVi, CoPAL): a planner writes subtasks with postconditions the harness can check; an
executor loop (a fresh context per subtask, at most 8 turns) does one subtask at a time; after each, code checks the
postcondition and, on failure, a reflector names the cause and picks retry / replan / infeasible. Only the rest of the
plan is redone. The subtask loops carry the run's plugins meant for sub-loops (recovery, reobserve)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from robomcp.agent.observation import parse_json, scene_of, unmet
from robomcp.agent.prompts import EXECUTOR_PROMPT, PLANNER_B, REFLECTOR_PROMPT, SUB_EXECUTOR_NOTE

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult


async def solve_hierarchical(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    def plan(current: str, done: list[str]) -> dict:
        done_note = f"\n已经完成的子任务：{'；'.join(done)}" if done else ""
        msg = h.llm.chat([{"role": "system", "content": h._with_memory(PLANNER_B)},
                          {"role": "user", "content": f"任务：{goal}{done_note}\n当前场景：{current}"}])
        p = parse_json(msg.content or "")
        return {"infeasible": p.get("infeasible") or [], "subtasks": p.get("subtasks") or []}

    first = scene_of(scene)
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
            missing = unmet(expect, scene_of(after), first)
            h._log(res, "check", goal=sub.get("goal"), passed=not missing, missing=missing)
            if not missing:
                done.append(str(sub.get("goal")))
                final_expect = expect
                # New information, new plan: a subtask that uncovered an object (a cup lifted off a cube) leaves
                # the planner's queue blind to it, since the plan was written before anyone could see it.
                visible = {o["name"] for o in (scene_of(after) or {}).get("objects", [])}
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
            verdict = parse_json(msg.content or "") or {"action": "retry", "advice": "", "cause": "other"}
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
        missing = unmet(final_expect, scene_of(after), first)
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
