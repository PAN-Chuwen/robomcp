"""Cross-episode memory: the `memory` config option, the lessons section in every architecture's prompts, and the
distil / consolidate / learn loop (robomcp.agent.memory). Driven offline by a scripted model."""

from __future__ import annotations

import asyncio
import json

import pytest

from robomcp.agent.architectures import ORDER_PROMPT, PLANNER_B
from robomcp.agent.harness import EXECUTOR_PROMPT, MEMORY_HEADER, Harness, harness_config, memory_note
from robomcp.agent.tasks import TASKS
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
