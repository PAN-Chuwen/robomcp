"""central_critique (HMAS-2): code runs the loop; each step a central planner proposes the arms' next actions, one
critic call per arm checks its share (with code checks of reach and the lens), and code executes the agreed actions
together. No tool loop: tool-loop plugins do not apply."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.coordination import History, action_line, actions_of, execute, facts, read_scene
from robomcp.agent.observation import parse_json
from robomcp.agent.prompts import CC_CRITIC, CC_PLANNER

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult

MAX_CRITIQUE = 2  # central_critique: planner revisions per step after critics object


async def solve_central_critique(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    history = History()
    current = parse_json(scene)
    for _ in range(h.max_turns):
        feedback = ""
        proposal: dict = {}
        for attempt in range(MAX_CRITIQUE + 1):
            msg = h.llm.chat([{"role": "system", "content": CC_PLANNER},
                              {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}\n"
                               f"做过的动作和结果：\n{history.text()}{feedback}"}])
            proposal = parse_json(msg.content or "")
            actions = actions_of(proposal.get("actions"))
            h._log(res, "coord_plan", actions=[action_line(*a) for a in actions], done=bool(proposal.get("done")),
                   attempt=attempt + 1)
            if not actions or attempt == MAX_CRITIQUE:
                break
            issues = []
            for arm in dict.fromkeys(a for a, _, _ in actions):
                mine = [action_line(*a) for a in actions if a[0] == arm]
                others = [action_line(*a) for a in actions if a[0] != arm]
                c = parse_json(h.llm.chat([
                    {"role": "system", "content": CC_CRITIC.format(arm=arm)},
                    {"role": "user", "content": f"任务：{goal}\n分给 {arm} 的动作：{mine}\n另一台臂同时的动作：{others or '无'}\n"
                     f"谁够得到什么（代码算的）：\n{facts(current)}\n做过的动作和结果：\n{history.text()}"}]).content or "")
                ok = bool(c.get("ok", True))
                h._log(res, "critique", arm=arm, ok=ok, issue=c.get("issue"))
                if not ok:
                    issues.append(f"{arm} 的检查者：{c.get('issue')}")
            if not issues:
                break
            feedback = "\n上一个方案被否决：" + "；".join(issues) + "。请改一下。"
        actions = actions_of(proposal.get("actions"))
        if not actions:
            res.final_text = str(proposal.get("reason") or "done")
            return
        actions = list({a: (a, t, g) for a, t, g in actions}.values())  # one action per arm
        results = await execute(h, robot, res, actions)
        history.add(actions, results)
        current = await read_scene(h, robot, res)
    res.final_text = "(max steps reached, stopped)"
