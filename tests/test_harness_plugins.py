"""The harness's switchable parts driven by a scripted model: reobserve, guided recovery, verify that sends the
executor back, an infeasible plan, closed_loop's checks, orchestrator's thinking tools and dsh's delegate.

Each test pins what the harness does around the model (which tool calls it adds, what it appends, which events it
logs), so moving these parts into plugins (robomcp.agent.plugins) can be checked call for call.
"""

from __future__ import annotations

import asyncio
import faulthandler

import pytest

from robomcp.agent.harness import Harness
from robomcp.eval.tasks import TASKS
from test_architectures import Scripted  # tests/ is on sys.path (pytest rootdir-relative import)

TASK = {t.key: t for t in TASKS}


@pytest.fixture(autouse=True)
def hard_timeout():
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def _run(mode: str, llm: Scripted, task: str = "red", config: dict | None = None):
    t = TASK[task]
    h = Harness(mode=mode, llm=llm, verbose=False, scene=t.scene, scenario=t.scenario, config=config)
    return t, asyncio.run(h.run(t.goal, seed=1))


def _kinds(res) -> list[str]:
    return [e["kind"] for e in res.events]


PACK_RED = [("pick", {"object_name": "red_cube"}), ("place_in_tray", {})]


def test_reobserve_looks_again_before_accepting_done():
    llm = Scripted([*PACK_RED, ("say", "完成"), ("say", "确认完成")])
    t, res = _run("bare", llm, config={"reobserve": True})
    assert t.check(res.truth_before, res.truth_after)
    assert _kinds(res).count("reobserve") == 1
    assert "完成前复查" in llm.seen[3][-1]["content"]  # the 4th model call sees the fresh scene


def test_guided_recovery_appends_the_hint_for_the_failure_code():
    llm = Scripted([("pick", {"object_name": "purple_cube"}), ("say", "做不到")])
    _, res = _run("bare", llm, config={"recovery": "guided"})
    tool_msg = llm.seen[1][-1]
    assert tool_msg["role"] == "tool" and "提示：" in tool_msg["content"]


def test_a_failed_verdict_sends_the_executor_back_and_the_second_passes():
    llm = Scripted([("say", "完成"), ("say", '{"passed": false, "reason": "红色方块不在托盘里"}'),
                    *PACK_RED, ("say", "完成"), ("say", '{"passed": true, "reason": "在托盘里"}')])
    t, res = _run("verify", llm)
    assert t.check(res.truth_before, res.truth_after)
    assert [e["verdict"]["passed"] for e in res.events if e["kind"] == "verify"] == [False, True]
    assert res.verifier_rounds == 2


def test_an_infeasible_plan_is_reported_and_nothing_moves():
    llm = Scripted([("say", '{"feasible": false, "reason": "没有紫色方块", "steps": []}')])
    _, res = _run("plan", llm, task="red")
    assert res.reported == "没有紫色方块" and res.tool_calls == 0
    assert any(e["kind"] == "harness_call" and e["name"] == "report_infeasible" for e in res.events)


def test_a_feasible_plan_reaches_the_executor_as_steps():
    llm = Scripted([("say", '{"feasible": true, "reason": "", "steps": ["pick red_cube", "place_in_tray"]}'),
                    *PACK_RED, ("say", "完成"), ("say", '{"passed": true, "reason": "ok"}')])
    t, res = _run("plan", llm)
    assert t.check(res.truth_before, res.truth_after)
    assert "计划步骤：pick red_cube；place_in_tray" in llm.seen[1][1]["content"]


def test_closed_loop_annotates_results_and_reobserves_on_change():
    llm = Scripted([*PACK_RED, ("say", "完成"), ("say", "确认")])
    t, res = _run("closed_loop", llm)
    assert t.check(res.truth_before, res.truth_after)
    assert "[状态]" in llm.seen[1][-1]["content"]  # the tracker's summary rides on the tool result


def test_orchestrator_answers_its_thinking_tools_itself():
    llm = Scripted([("consult_planner", {"question": "先做什么"}), ("say", "先 pick red_cube"),
                    *PACK_RED, ("verify", {"condition": "red_cube 在托盘里"}), ("say", '{"passed": true, "reason": "是"}'),
                    ("say", "完成")])
    t, res = _run("orchestrator", llm)
    assert t.check(res.truth_before, res.truth_after)
    assert [e["tool"] for e in res.events if e["kind"] == "think"] == ["consult_planner"]
    assert [e["verdict"]["passed"] for e in res.events if e["kind"] == "verify"] == [True]
    assert res.think_calls == 2  # both answered by the harness, not the robot


def test_dsh_delegate_runs_a_fresh_subloop_and_returns_its_text():
    llm = Scripted([("delegate", {"task": "把红色方块放进托盘"}), *PACK_RED, ("say", "子任务完成"),
                    ("goal_update", {"phase": "complete", "message": "done"}), ("say", "完成")])
    t, res = _run("dsh", llm)
    assert t.check(res.truth_before, res.truth_after)
    assert [e["phase"] for e in res.events if e["kind"] == "delegate"] == ["start", "end"]
    assert llm.seen[1][1]["content"].startswith("任务：把红色方块放进托盘")  # the subloop starts from a fresh context


def test_every_preset_is_a_skeleton_its_plugins_can_run_on():
    from robomcp.agent.harness import PRESETS, harness_config, skeleton_of

    skeletons = {skeleton_of(harness_config({"mode": m})) for m in PRESETS}
    assert skeletons == {"classic", "hierarchical", "code", "world_model", "central_critique", "dialog", "dag"}
    assert skeleton_of(harness_config({"mode": "closed_loop"})) == "classic"


@pytest.mark.parametrize("config", [{"mode": "hierarchical", "verification": "end"},
                                    {"mode": "hierarchical", "planning": "upfront"},
                                    {"mode": "world_model", "reobserve": True},
                                    {"mode": "dag", "recovery": "guided"}])
def test_a_plugin_its_skeleton_cannot_run_is_an_error_not_a_silent_no_op(config):
    from robomcp.agent.harness import harness_config

    with pytest.raises(ValueError, match="skeleton cannot run"):
        harness_config(config)


def test_plugins_combine_freely_on_classic():
    from robomcp.agent.harness import harness_config, switched_on

    cfg = harness_config({"mode": "dsh", "planning": "upfront", "reobserve": True, "verification": "end",
                          "recovery": "guided"})
    assert switched_on(cfg) == ["recovery", "planning", "reobserve", "verification"]
