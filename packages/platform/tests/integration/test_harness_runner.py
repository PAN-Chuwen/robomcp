"""HarnessRunner end to end: real harness, MCP server subprocess and MuJoCo, with a scripted model."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fakes import PUT_RED_IN_TRAY, ScriptedLLM

from robomcp_platform.runner import EpisodeSpec, HarnessRunner, resolve_task
from robomcp_platform.storage import LocalStore
from robomcp_platform.worker import Worker


def _spec(task: dict, seed: int = 2, config: dict | None = None) -> EpisodeSpec:
    ids = [uuid.uuid4() for _ in range(6)]
    return EpisodeSpec(*ids, task_key=task["key"], task=task, agent_config=config or {"mode": "bare"}, seed=seed,
                       repeat_index=0, attempt=1)


def _runner(tmp_path: Path, calls=PUT_RED_IN_TRAY) -> HarnessRunner:
    return HarnessRunner(store=LocalStore(tmp_path / "artifacts"), llm_factory=lambda cfg: ScriptedLLM(calls))


def test_scores_success_and_stores_artifacts(tmp_path):
    result = _runner(tmp_path).run(_spec({"key": "red"}))
    assert result.success is True
    assert result.metrics["tool_calls"] == 3 and result.metrics["blocked_actions"] == 0
    assert set(result.metrics["fingerprint"]) == {"model", "code", "mujoco"}
    trace = Path(result.trace_uri.removeprefix("file://"))
    log = Path(result.episode_log_uri.removeprefix("file://"))
    start = json.loads(trace.read_text().splitlines()[0])
    assert start["episode_log"] == log.name  # replay can find the episode log next to the trace


def test_scores_from_truth_not_the_agents_claim(tmp_path):
    # Seed 1 slips on the first placement; with "delayed" the tool result still says the cube is in the tray
    # and the scripted agent declares success, but the episode log's truth does not.
    task = {"key": "red", "perturbations": {"slip": 0.5, "slip_mode": "delayed"}}
    result = _runner(tmp_path).run(_spec(task, seed=1))
    assert result.success is False


def test_counts_blocked_actions(tmp_path):
    calls = [("move_to", {"x": 0.2, "y": 0.0, "z": -0.05}), *PUT_RED_IN_TRAY]
    result = _runner(tmp_path, calls).run(_spec({"key": "red"}))
    assert result.metrics["blocked_actions"] == 1 and result.success is True
    assert result.metrics["failures"] == {"gate_blocked": 1}


def test_physical_metrics_come_from_the_episode_log(tmp_path):
    m = _runner(tmp_path).run(_spec({"key": "red"})).metrics
    assert m["failures"] == {}
    assert "tray" in m["contacts_with"] and m["contact_steps"] > 0  # the jaw rubs the tray wall on release
    assert 0 < m["max_ik_residual_mm"] <= 4.0 and m["max_tracking_error_rad"] < 0.02
    assert 0.2 < m["gripper_path_m"] < 3.0 and m["sim_seconds"] > 3


def test_runs_with_camera_perception(tmp_path):
    task = {"key": "red", "perturbations": {"perception": "colour-depth", "depth_noise_m": 0.001}}
    result = _runner(tmp_path).run(_spec(task))
    log = Path(result.episode_log_uri.removeprefix("file://"))
    header = json.loads(log.read_text().splitlines()[0])
    assert header["perception"] == "colour-depth" and header["perception_config"]["depth_noise_m"] == 0.001
    assert result.success is True


DELAYED = {"key": "red", "perturbations": {"slip": 0.5, "slip_mode": "delayed"}}
# Claims done after the first placement, then (if asked to look again) picks and places once more.
CLAIM_THEN_RETRY = [*PUT_RED_IN_TRAY, ("__say__", "完成"), ("pick", {"object_name": "red_cube"}), ("place_in_tray", {})]


@pytest.mark.parametrize(("config", "success"), [({"mode": "bare"}, False),
                                                 ({"mode": "bare", "reobserve": True}, True)])
def test_reobserve_catches_a_delayed_slip_without_a_verifier(tmp_path, config, success):
    # Seed 1 slips on the first placement; only a harness that looks again before accepting "done" retries.
    result = _runner(tmp_path, CLAIM_THEN_RETRY).run(_spec(DELAYED, seed=1, config=config))
    assert result.success is success and result.metrics["verifier_rounds"] == 0


def test_guided_recovery_appends_a_hint_to_failures(tmp_path):
    calls = [("pick", {"object_name": "purple_cube"}), ("report_infeasible", {"reason": "no purple cube"})]
    llm = ScriptedLLM(calls)
    runner = HarnessRunner(store=LocalStore(tmp_path / "a"), llm_factory=lambda cfg: llm)
    result = runner.run(_spec({"key": "red"}, config={"mode": "bare", "recovery": "guided"}))
    trace = [json.loads(line) for line in Path(result.trace_uri.removeprefix("file://")).read_text().splitlines()]
    assert trace[0]["config"]["recovery"] == "guided" and result.metrics["failures"] == {"unknown_object": 1}
    tool_replies = [m["content"] for m in llm.last_messages if m.get("role") == "tool"]
    assert "提示" in tool_replies[0] and "提示" not in tool_replies[1]


def test_closed_loop_notices_the_slip_when_it_looks_again_before_done(tmp_path):
    result = _runner(tmp_path, CLAIM_THEN_RETRY).run(_spec(DELAYED, seed=1, config={"mode": "closed_loop"}))
    assert result.success is True
    trace = [json.loads(line) for line in Path(result.trace_uri.removeprefix("file://")).read_text().splitlines()]
    reobserve = next(e for e in trace if e["kind"] == "reobserve")
    assert any("left the tray" in c for c in reobserve["changes"])  # the harness saw red_cube leave the tray


PLAN_RED = json.dumps({"infeasible": [], "subtasks": [{"goal": "把 red_cube 放进箱子",
                                                         "expect": {"in_tray": ["red_cube"]}}]})


def test_hierarchical_checks_each_subtask_postcondition(tmp_path):
    calls = [("__say__", PLAN_RED), ("pick", {"object_name": "red_cube"}), ("place_in_tray", {}), ("__say__", "完成")]
    result = _runner(tmp_path, calls).run(_spec({"key": "red"}, config={"mode": "hierarchical"}))
    trace = [json.loads(line) for line in Path(result.trace_uri.removeprefix("file://")).read_text().splitlines()]
    checks = [e for e in trace if e["kind"] == "check"]
    assert result.success is True and checks[0]["passed"] is True and checks[-1]["goal"] == "final check"


def test_hierarchical_reports_what_the_planner_found_infeasible(tmp_path):
    plan = json.dumps({"infeasible": [{"item": "purple_cube", "reason": "场景里没有"}], "subtasks": []})
    result = _runner(tmp_path, [("__say__", plan)]).run(_spec({"key": "yellow_trap"}, config={"mode": "hierarchical"}))
    log = [json.loads(line) for line in Path(result.episode_log_uri.removeprefix("file://")).read_text().splitlines()]
    assert log[-1]["truth"]["reported_infeasible"].startswith("purple_cube")


def test_orchestrator_answers_thinking_tools_itself(tmp_path):
    calls = [("pick", {"object_name": "red_cube"}), ("place_in_tray", {}),
             ("verify", {"condition": "red_cube 在箱子里"}), ("__say__", "完成")]
    result = _runner(tmp_path, calls).run(_spec({"key": "red"}, config={"mode": "orchestrator"}))
    assert result.success is True and result.metrics["think_calls"] == 1 and result.metrics["verifier_rounds"] == 1
    assert result.metrics["tool_calls"] == 2  # verify is not a robot tool call


def test_orchestrator_inspect_image_sends_the_camera_frame_to_the_model(tmp_path):
    calls = [("inspect_image", {"question": "红色方块在哪"}), ("__say__", "在桌上"),
             ("pick", {"object_name": "red_cube"}), ("place_in_tray", {}), ("__say__", "完成")]
    llm = ScriptedLLM(calls)
    runner = HarnessRunner(store=LocalStore(tmp_path / "a"), llm_factory=lambda cfg: llm)
    result = runner.run(_spec({"key": "red"}, config={"mode": "orchestrator"}))
    assert result.success is True and result.metrics["think_calls"] == 1
    trace = [json.loads(line) for line in Path(result.trace_uri.removeprefix("file://")).read_text().splitlines()]
    assert any(e["kind"] == "think" and e["tool"] == "inspect_image" for e in trace)


def test_unknown_check_is_rejected():
    with pytest.raises(ValueError, match="unknown check"):
        resolve_task({"key": "fold_towel"})


def test_worker_runs_an_experiment_end_to_end(make_org, sm, settings, tmp_path):
    org = make_org()
    exp = org.experiment([{"key": "red"}], seeds=[2], agent_config={"mode": "bare"})
    worker = Worker(sm, _runner(tmp_path), settings, "w-e2e")
    assert worker.run_once() is True
    episodes = org.ok("GET", f"/v1/experiments/{exp['id']}/episodes")
    ep = episodes[0] if isinstance(episodes, list) else episodes["items"][0]
    assert ep["status"] == "succeeded" and ep["trace_uri"].startswith("file://")
    summary = org.ok("GET", f"/v1/experiments/{exp['id']}")
    assert summary["status"] == "completed"
    assert summary["results"]["successes"] == summary["results"]["scored"] == 1
