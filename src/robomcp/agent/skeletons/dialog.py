"""dialog (RoCo): code runs the loop; each round each arm's model makes one call on a shared message board, and when
both agree code executes their latest proposals together (holding back a lens conflict). No tool loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.agent.coordination import History, check_action, execute, facts, lens_conflict, read_scene
from robomcp.agent.observation import parse_json
from robomcp.agent.prompts import DIALOG_AGENT

if TYPE_CHECKING:
    from robomcp.agent.harness import Harness, RunResult

MAX_TALK = 4  # dialog: messages per round (a, b, a, b) before the latest proposals are taken


async def solve_dialog(h: Harness, robot, tools, goal: str, scene: str, res: RunResult) -> None:
    arms = list(h.arms or ["a", "b"])
    board: list[str] = []
    history = History()
    current = parse_json(scene)
    for rnd in range(h.max_turns):
        proposals: dict[str, dict] = {}
        for turn in range(MAX_TALK):
            arm = arms[turn % len(arms)]
            other = next(a for a in arms if a != arm)
            msg = h.llm.chat([
                {"role": "system", "content": DIALOG_AGENT.format(arm=arm, other=other)},
                {"role": "user", "content": f"任务：{goal}\n谁够得到什么（代码算的）：\n{facts(current)}\n"
                 f"做过的动作和结果：\n{history.text()}\n留言板：\n" + ("\n".join(board[-12:]) or "（空）")}])
            d = parse_json(msg.content or "")
            proposals[arm] = d
            board.append(f"[{arm}] {d.get('say', '')}")
            h._log(res, "board", arm=arm, round=rnd + 1, say=d.get("say"), action=d.get("action"),
                   agree=bool(d.get("agree")), done=bool(d.get("done")))
            if len(proposals) == len(arms) and d.get("agree"):
                break
        actions = [(arm, p["action"]["tool"], dict(p["action"].get("args") or {})) for arm, p in proposals.items()
                   if isinstance(p.get("action"), dict) and isinstance(p["action"].get("tool"), str)]
        if not actions:
            if all(p.get("done") for p in proposals.values()):
                res.final_text = "；".join(f"{a}: {p.get('say', '')}" for a, p in proposals.items())
                return
            continue
        problems = [f"{a}:{t} 不行：{why}" for a, t, g in actions if (why := check_action(a, t, g, current))]
        if (conflict := lens_conflict(actions, current)) is not None:
            problems.append(conflict)
        if problems:
            board.append("[harness] 这一轮没有执行：" + "；".join(problems))
            h._log(res, "rejected", round=rnd + 1, problems=problems)
            continue
        results = await execute(h, robot, res, actions)
        history.add(actions, results)
        board.append("[harness] 执行了：" + history.lines[-1])
        current = await read_scene(h, robot, res)
    res.final_text = "(max rounds reached, stopped)"
