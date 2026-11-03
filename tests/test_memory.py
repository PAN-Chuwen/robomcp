"""Cross-episode memory: the `memory` config option, the lessons section in every architecture's prompts, and the
distil / consolidate / learn loop (robomcp.agent.memory). Driven offline by a scripted model."""

from __future__ import annotations

import asyncio
import json

import pytest

from robomcp.agent.prompts import ORDER_PROMPT, PLANNER_B
from robomcp.agent.harness import Harness, harness_config, memory_note
from robomcp.agent.prompts import EXECUTOR_PROMPT, MEMORY_HEADER
from robomcp.agent.memory import consolidate, distill, learn, merge, truth_diff
from robomcp.eval.tasks import TASKS
from test_architectures import Scripted  # tests/ is on sys.path (pytest rootdir-relative import)

TASK = {t.key: t for t in TASKS}
LESSON = "订单要的物体看不到时，先拿开可能盖住它的东西（比如倒扣的杯子）再找，不要直接上报做不到"
MEMORY = {"lessons": [LESSON]}


def _run(mode: str, llm: Scripted, config: dict | None = None, task: str = "pack_missing", seed: int = 1):
    t = TASK[task]
    h = Harness(mode=mode, llm=llm, verbose=False, scene=t.scene, scenario=t.scenario, config=config)
    return h, asyncio.run(h.run(t.goal, seed=seed))


def _system(call: list[dict]) -> str:
    return call[0]["content"]


# ------------------------------------------------------------------------------------------------- config


def test_memory_config_accepts_lessons():
    assert harness_config({"mode": "verify", "memory": MEMORY})["memory"] == MEMORY
    assert harness_config({"mode": "verify", "memory": {"lessons": []}})["memory"] == {"lessons": []}
    assert "memory" not in harness_config({"mode": "verify"})


@pytest.mark.parametrize("memory", [
    ["a lesson"],  # not an object
    {"lessons": "a lesson"},  # not a list
    {"lessons": ["ok"], "source": "x.json"},  # unknown key
    {"lessons": [3]},
    {"lessons": ["  "]},
    {"lessons": ["x" * 301]},
    {"lessons": [f"lesson {i}" for i in range(13)]},
])
def test_memory_config_rejects_bad_shapes(memory):
    with pytest.raises(ValueError):
        harness_config({"mode": "verify", "memory": memory})


def test_memory_note_is_empty_without_lessons():
    assert memory_note({}) == "" and memory_note({"memory": {"lessons": []}}) == ""
    note = memory_note({"memory": {"lessons": ["a", "b"]}})
    assert note == f"\n\n{MEMORY_HEADER}\n- a\n- b"


# ------------------------------------------------------------------------------------------------ prompts

REPORT = [("report_infeasible", {"reason": "no purple cube"}), ("say", "做不到，已上报"),
          ("say", json.dumps({"passed": True, "reason": "reported"}))]


def test_lessons_reach_the_executor_prompt_and_the_trace():
    llm = Scripted(REPORT)
    h, res = _run("verify", llm, {"memory": MEMORY})
    assert _system(llm.seen[0]) == EXECUTOR_PROMPT + memory_note({"memory": MEMORY})
    assert LESSON in _system(llm.seen[0])
    assert LESSON not in _system(llm.seen[-1])  # the verifier judges from facts, without lessons
    assert [e["lessons"] for e in res.events if e["kind"] == "memory"] == [1]
    assert h.mode == "verify"  # lessons are content, not a different design


def test_no_lessons_leave_every_prompt_unchanged():
    llm = Scripted(REPORT)
    _, res = _run("verify", llm)
    assert _system(llm.seen[0]) == EXECUTOR_PROMPT
    assert "memory" not in [e["kind"] for e in res.events]

    empty = Scripted(REPORT)
    _run("verify", empty, {"memory": {"lessons": []}})
    assert [m for call in empty.seen for m in call] == [m for call in llm.seen for m in call]

    plan = Scripted([("say", json.dumps({"infeasible": [{"item": "purple_cube", "reason": "absent"}], "subtasks": []}))])
    _run("hierarchical", plan)
    assert _system(plan.seen[0]) == PLANNER_B

    order = Scripted([("say", json.dumps({"pack": ["purple_cube"]})), ("say", json.dumps({"covers": []}))])
    _run("world_model", order)
    assert _system(order.seen[0]) == ORDER_PROMPT


def test_lessons_reach_hierarchical_planner_and_sub_executor():
    plan = {"infeasible": [], "subtasks": [{"goal": "look for purple_cube", "expect": {"in_tray": ["purple_cube"]}}]}
    llm = Scripted([("say", json.dumps(plan)), ("say", "看不到"),  # sub-executor stops at once
                    ("say", json.dumps({"action": "infeasible", "item": "purple_cube", "cause": "perception"}))])
    _run("hierarchical", llm, {"memory": MEMORY})
    planner, executor, reflector = llm.seen[:3]
    assert _system(planner) == PLANNER_B + memory_note({"memory": MEMORY})
    assert LESSON in _system(executor) and LESSON in _system(reflector)


def test_lessons_reach_world_model_order_and_cover_questions():
    llm = Scripted([("say", json.dumps({"pack": ["purple_cube"]})), ("say", json.dumps({"covers": []}))])
    _, res = _run("world_model", llm, {"memory": MEMORY})
    order, cover = llm.seen[:2]
    assert _system(order) == ORDER_PROMPT + memory_note({"memory": MEMORY})
    assert cover[0]["role"] == "user" and cover[0]["content"].endswith(LESSON)
    assert [e["action"] for e in res.events if e["kind"] == "action"] == ["report"]


# ------------------------------------------------------------------------------------- distil / consolidate


def test_distill_parses_lessons_and_drops_scene_specific_ones():
    llm = Scripted([("say", "```json\n" + json.dumps({"lessons": [
        LESSON, "把蓝色方块放在 (0.25, 0.10) 附近", "先拿开 cyan_cup", "seed 3 的杯子下面有方块", "当夹爪被挡住时，先挪开挡路的东西"]})
        + "\n```")])
    dropped: list = []
    lessons = distill(llm, "订单", "failure", "pick(...) -> 失败 not_detected", "箱子里：无",
                      object_names=["cyan_cup", "blue_cube"], dropped=dropped)
    assert lessons == [LESSON, "当夹爪被挡住时，先挪开挡路的东西"]
    assert [d["reason"] for d in dropped] == ["coordinates or distances", "names a scene object (cyan_cup)",
                                              "mentions a seed"]
    prompt = llm.seen[0][1]["content"]
    assert "结果：失败" in prompt and "not_detected" in prompt and "箱子里：无" in prompt
    assert distill(Scripted([("say", "no json here")]), "订单", "failure", "", "") == []


def test_distill_keeps_at_most_two():
    llm = Scripted([("say", json.dumps({"lessons": ["当甲时做乙", "当丙时做丁", "当戊时做己"]}))])
    assert distill(llm, "订单", "recovered", "", "") == ["当甲时做乙", "当丙时做丁"]


def test_consolidate_merges_with_the_model_and_keeps_sources():
    llm = Scripted([("say", json.dumps({"lessons": [{"text": "合并后的经验", "from": [1, 3]}, {"text": "第二条", "from": [2]}]}))])
    assert merge(llm, ["旧一", "旧二"], ["新一"]) == [("合并后的经验", [0, 2]), ("第二条", [1])]
    assert "（新）新一" in llm.seen[0][1]["content"]
    assert consolidate(Scripted([]), ["旧一"], []) == ["旧一"]  # nothing new: no model call
    assert merge(Scripted([]), [], ["甲", "甲"]) == [("甲", [0, 1])]  # empty bank: no model call either


def test_consolidate_falls_back_to_dedup_and_cap():
    old = ["当抓取失败时，先看清物体现在在哪再重试", "当夹爪被挡住时，先把挡路的东西挪开", "当订单要的物体看不到时，拿开可能盖住它的东西",
           "当箱子满了时，上报做不到并说明原因", "当物体放下后滑落时，重新抓起它", "当目标够不着时，不要重试，直接上报",
           "当同事可能动过箱子时，宣布完成前再看一遍", "当订单自相矛盾时，上报矛盾的地方", "当别人的东西被碰倒时，先扶起来再继续",
           "当安全闸拦下坐标时，换一个工作空间内的点", "当夹爪里还有东西时，先放下再抓别的", "当物体名不存在时，不要猜别的名字"]
    near = old[3].replace("原因", "原因。")  # differs only in punctuation
    bad = Scripted([("say", "not json")])
    merged = merge(bad, old, [near, "当罐子立不稳时，换一个平整的地方放"])
    texts = [t for t, _ in merged]
    assert len(texts) == 12 and texts[-1] == "当罐子立不稳时，换一个平整的地方放"
    assert texts[-2] == near and old[3] not in texts  # the newer wording replaced the old one, its sources joined
    assert merged[-2][1] == [3, 12]
    assert old[0] not in texts  # the cap drops the oldest
    leaky = Scripted([("say", json.dumps({"lessons": ["放到 (0.3, 0.1)"]}))])
    assert consolidate(leaky, ["当甲时做乙"], ["当丙时做丁"]) == ["当甲时做乙", "当丙时做丁"]


def test_truth_diff_names_what_the_camera_never_saw(tmp_path):
    from robomcp.agent.harness import RunResult

    log = tmp_path / "run.env.jsonl"
    seen = {"objects": [{"name": "cyan_cup", "position": [0.2, 0.0, 0.02], "in_tray": False}]}
    log.write_text("\n".join(json.dumps(r) for r in [
        {"kind": "episode"},
        {"kind": "step", "step": 0, "observation": {"ok": True, "scene": seen}},
        {"kind": "step", "step": 1, "observation": seen}]))
    truth = {"objects": [{"name": "cyan_cup", "position": [0.2, 0.0, 0.02], "in_tray": False},
                         {"name": "blue_cube", "position": [0.2, 0.0, 0.012], "in_tray": False}],
             "gripper": {"holding": None}, "reported_infeasible": "blue_cube: not seen"}
    res = RunResult(goal="g", mode="verify", truth_before=truth, truth_after=truth, episode_log=str(log))
    facts = truth_diff(res)
    assert "一次都没看到的：['blue_cube']；blue_cube 和 cyan_cup 在同一处" in facts and "blue_cube: not seen" in facts
    assert "0.2" not in facts  # no positions


# ------------------------------------------------------------------------------------------------ learn loop


def test_learn_writes_the_bank_with_provenance_after_each_episode(tmp_path):
    first, second = LESSON, "当订单要的东西找不到时，必须用 report_infeasible 上报原因"
    agent = Scripted([("say", "没有紫色方块")])  # bare mode, no report: both episodes fail (the counter restarts per run)
    distiller = Scripted([
        ("say", json.dumps({"lessons": [first, "放到 (0.25, 0.1)"]})),
        ("say", json.dumps({"lessons": [second]})),
        ("say", json.dumps({"lessons": [{"text": first, "from": [1]}, {"text": second, "from": [2]}]})),
    ])
    out = tmp_path / "memory" / "bank.json"
    logged: list[str] = []
    doc = asyncio.run(learn([TASK["pack_missing"]], [1, 2], out, {"mode": "bare"}, agent, distill_llm=distiller,
                            trace_dir=tmp_path / "traces", log=logged.append))
    assert json.loads(out.read_text()) == doc
    ep = doc["episodes"]
    assert [(e["task"], e["seed"], e["outcome"], e["lessons_in"], e["lessons_after"]) for e in ep] == [
        ("pack_missing", 1, "failure", 0, 1), ("pack_missing", 2, "failure", 1, 2)]
    assert ep[0]["distilled"] == [first] and ep[0]["dropped"][0]["reason"] == "coordinates or distances"
    assert [e["distill_usage"]["calls"] for e in ep] == [1, 2]  # episode 2 also merged into a non-empty bank
    assert [e["episode_usage"]["calls"] for e in ep] == [1, 1]
    assert doc["usage"]["distillation"]["calls"] == 3 and doc["usage"]["episodes"]["calls"] == 2
    assert doc["lessons"] == [{"text": first, "sources": [0]}, {"text": second, "sources": [1]}]
    assert harness_config(doc["agent_config"])["memory"] == {"lessons": [first, second]}
    assert first in _system(agent.seen[1]) and LESSON not in _system(agent.seen[0])  # episode 2 read the bank
    assert len(logged) == 2
