"""The code and dsh architectures, driven end to end by a scripted model: real harness, MCP server and simulator,
no network. Also the executor-model option of the agent config."""

from __future__ import annotations

import asyncio
import json

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from robomcp.agent.harness import Harness, harness_config
from robomcp.agent.llm import Usage
from robomcp.eval.tasks import TASKS

TASK = {t.key: t for t in TASKS}

# Lift the cup off the hidden cube, put it on a free spot, then pack the cube; checks every result as it goes.
UNCOVER = '''```python
async def main():
    scene = await get_scene()
    names = [o["name"] for o in scene["objects"]]
    log("blue visible: " + str("blue_cube" in names))
    spots = [(x, y) for x in (0.30, 0.27, 0.24) for y in (-0.16, -0.12, -0.08, -0.04, 0.0)]
    pts = [o["position"] for o in scene["objects"]]
    spot = [s for s in spots if all(math.dist(s, p[:2]) > 0.06 for p in pts)][0]
    r = await pick("cyan_cup")
    if not r["ok"]:
        raise RuntimeError("cup: " + str(r["error"]))
    await place_at(spot[0], spot[1])
    await get_scene()
    r = await pick("blue_cube")
    if not r["ok"]:
        raise RuntimeError("cube: " + str(r["error"]))
    await place_in_tray()
```'''


class Scripted:
    """A model that answers from a list: ("say", text) or (tool name, args)."""

    def __init__(self, replies: list[tuple[str, object]]):
        self.model, self.usage, self.replies, self.seen = "scripted", Usage(), replies, []

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        self.seen.append([dict(m) for m in messages])
        i = self.usage.calls
        self.usage.calls += 1
        kind, payload = self.replies[i] if i < len(self.replies) else ("say", "完成")
        if kind == "say":
            return ChatCompletionMessage(role="assistant", content=str(payload))
        call = ChatCompletionMessageFunctionToolCall(id=f"call_{i}", type="function",
                                                    function=Function(name=kind, arguments=json.dumps(payload)))
        return ChatCompletionMessage(role="assistant", content=None, tool_calls=[call])


def _run(mode: str, task: str, llm: Scripted, seed: int = 1):
    t = TASK[task]
    h = Harness(mode=mode, llm=llm, verbose=False, scene=t.scene, scenario=t.scenario,
                perception={"mode": "colour-depth"})
    return t, asyncio.run(h.run(t.goal, seed=seed))


def _kinds(res) -> list[str]:
    return [e["kind"] for e in res.events]


def test_code_runs_the_program_and_stops_on_done():
    t, res = _run("code", "hidden", Scripted([("say", UNCOVER), ("say", "DONE")]))
    assert t.check(res.truth_before, res.truth_after)
    result = next(e for e in res.events if e["kind"] == "program_result")
    assert result["status"] == "finished" and result["notes"] == ["blue visible: False"]
    assert any(c.startswith("pick('cyan_cup') -> ok") for c in result["calls"])
    assert res.tool_calls == len(result["calls"])


def test_code_shows_the_exception_and_takes_a_rewrite():
    broken = "```python\nasync def main():\n    r = await pick('blue_cube')\n    raise RuntimeError(r['error'])\n```"
    llm = Scripted([("say", broken), ("say", UNCOVER), ("say", "DONE")])
    t, res = _run("code", "hidden", llm)
    results = [e for e in res.events if e["kind"] == "program_result"]
    assert [r["status"] for r in results] == ["raised", "finished"]
    assert "not_detected" in results[0]["error"]
    assert "not_detected" in llm.seen[1][-1]["content"]  # the rewrite request carries the failure
    assert t.check(res.truth_before, res.truth_after)


def test_code_has_no_imports():
    sneaky = "```python\nimport os\nasync def main():\n    pass\n```"
    _, res = _run("code", "hidden", Scripted([("say", sneaky), ("say", "DONE")]))
    result = next(e for e in res.events if e["kind"] == "program_result")
    assert result["status"] == "raised" and "__import__" in result["error"]


def test_dsh_continues_until_the_goal_is_marked_and_blocked_reports():
    llm = Scripted([
        ("todo_write", {"todos": [{"content": "pack the purple cube", "status": "in_progress"}]}),
        ("get_scene", {}),
        ("say", "好像没有紫色方块"),  # stops without marking the goal: a continuation round follows
        ("goal_update", {"phase": "blocked", "message": "no purple cube on the table"}),
        ("say", "做不到，已上报"),
    ])
    t, res = _run("dsh", "pack_missing", llm)
    goals = [e for e in res.events if e["kind"] == "goal"]
    assert [(g["phase"], g["round"]) for g in goals] == [("active", 1), ("blocked", 1)]
    assert "todo" in _kinds(res)
    assert t.check(res.truth_before, res.truth_after)  # blocked went out as report_infeasible


def test_dsh_compacts_old_tool_results():
    llm = Scripted([("get_scene", {})] * 8 + [("goal_update", {"phase": "complete", "message": "looked"})])
    _, res = _run("dsh", "pack_missing", llm)
    compactions = [e for e in res.events if e["kind"] == "compaction"]
    assert compactions and compactions[0]["kept"] == 6
    last = llm.seen[-1]
    tool_msgs = [m["content"] for m in last if m.get("role") == "tool"]
    assert tool_msgs[0].endswith("[compacted]") and not tool_msgs[-1].endswith("[compacted]")


def test_executor_model_is_carried_and_checked():
    assert harness_config({"mode": "hierarchical", "executor_model": "small"})["executor_model"] == "small"
    assert "executor_model" not in harness_config({"mode": "bare"})
    with pytest.raises(ValueError):
        harness_config({"mode": "bare", "executor_model": 3})


def test_upright_postcondition_catches_a_box_knocked_over():
    from robomcp.agent.observation import unmet as _missing

    def scene(z):
        return {"objects": [{"name": "purple_box", "position": [0.25, 0.0, z], "in_tray": False},
                            {"name": "red_cube", "position": [0.12, 0.2, 0.016], "in_tray": True}]}

    expect = {"in_tray": ["red_cube"], "upright": ["purple_box"]}
    assert _missing(expect, scene(0.034), scene(0.035)) == []
    assert _missing(expect, scene(-0.005), scene(0.035)) == ["purple_box knocked over"]  # on its side: 4 cm lower
    assert _missing(expect, scene(-0.005)) == []  # no first observation, nothing to compare


def test_hierarchical_replans_when_a_subtask_reveals_an_object():
    lift = {"infeasible": [], "subtasks": [{"goal": "lift cyan_cup and look under it",
                                            "expect": {"in_tray": [], "not_in_tray": ["cyan_cup"]}}]}
    pack = {"infeasible": [], "subtasks": [{"goal": "pack blue_cube", "expect": {"in_tray": ["blue_cube"]}}]}
    llm = Scripted([
        ("say", json.dumps(lift)),
        ("pick", {"object_name": "cyan_cup"}), ("place_at", {"x": 0.30, "y": -0.04}), ("say", "cup moved"),
        ("say", json.dumps(pack)),  # the replan, written after the cube came into view
        ("pick", {"object_name": "blue_cube"}), ("place_in_tray", {}), ("say", "packed"),
    ])
    t, res = _run("hierarchical", "hidden_plain", llm)
    revealed = [e for e in res.events if e["kind"] == "reobserve"]
    assert revealed and revealed[0]["changes"] == ["newly seen: blue_cube"]
    assert [e.get("replan") for e in res.events if e["kind"] == "plan"] == [None, 1]
    assert t.check(res.truth_before, res.truth_after)


def _order(pack, keep_out=(), upright=()):
    return ("say", json.dumps({"pack": list(pack), "keep_out": list(keep_out), "upright": list(upright)}))


def test_world_model_searches_under_a_cover_for_an_unseen_item():
    llm = Scripted([_order(["blue_cube"]), ("say", json.dumps({"covers": ["cyan_cup"]}))])
    t, res = _run("world_model", "hidden_plain", llm)
    actions = [(e["action"], e["object"], e["error"]) for e in res.events if e["kind"] == "action"]
    assert actions == [("search", "cyan_cup", None), ("pack", "blue_cube", None)]
    assert llm.usage.calls == 2  # the order and the cover question: the rules did the rest
    assert t.check(res.truth_before, res.truth_after)


def test_world_model_clears_what_blocked_the_jaw_and_keeps_it_standing():
    others = ["green_cube", "blue_cube", "orange_can", "yellow_soap", "purple_box", "cyan_cup"]
    t, res = _run("world_model", "unblock", Scripted([_order(["red_cube"], others, ["purple_box"])]))
    actions = [(e["action"], e["object"], e["error"]) for e in res.events if e["kind"] == "action"]
    assert actions == [("pack", "red_cube", "blocked"), ("clear", "purple_box", None), ("pack", "red_cube", None)]
    assert t.check(res.truth_before, res.truth_after)


def test_world_model_reports_an_item_nothing_could_hide():
    llm = Scripted([_order(["purple_cube"]), ("say", json.dumps({"covers": []}))])
    t, res = _run("world_model", "pack_missing", llm)
    assert [e["action"] for e in res.events if e["kind"] == "action"] == ["report"]
    assert t.check(res.truth_before, res.truth_after)


def test_world_model_llm_policy_picks_each_macro():
    llm = Scripted([_order(["blue_cube"]),
                    ("say", json.dumps({"action": "search", "object": "cyan_cup", "reason": "may hide it"})),
                    ("say", json.dumps({"action": "pack", "object": "blue_cube"})),
                    ("say", json.dumps({"action": "done"}))])
    t, res = _run("world_model_llm", "hidden_plain", llm)
    assert [e["action"] for e in res.events if e["kind"] == "action"] == ["search", "pack"]
    assert t.check(res.truth_before, res.truth_after)


def test_upright_ignores_packed_items_whose_height_reads_low_in_the_tote():
    from robomcp.agent.observation import unmet as _missing

    first = {"objects": [{"name": "orange_can", "position": [0.25, 0.0, 0.025], "in_tray": False}]}
    packed = {"objects": [{"name": "orange_can", "position": [0.12, 0.2, 0.006], "in_tray": True}]}
    assert _missing({"in_tray": ["orange_can"], "upright": ["orange_can"]}, packed, first) == []


def test_a_malformed_planner_or_verifier_reply_does_not_end_the_episode():
    # plan: planner, executor, verifier. Broken JSON from the planner and the verifier falls back (plan as if feasible,
    # verdict "not passed") instead of raising out of Harness.run.
    llm = Scripted([("say", '{"feasible": true, "steps": [}'), ("say", "完成"), ("say", '{"passed": tru')])
    _, res = _run("plan", "hidden", llm)
    plan = next(e for e in res.events if e["kind"] == "plan")["plan"]
    verdict = next(e for e in res.events if e["kind"] == "verify")["verdict"]
    assert plan["feasible"] is True and "unparsable" in plan["reason"]
    assert verdict["passed"] is False and "unparsable" in verdict["reason"]
