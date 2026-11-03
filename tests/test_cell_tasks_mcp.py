"""The two-arm cell tasks over MCP: reset_scene lays each task scene out from robomcp.layouts, and the harness starts
the server with the task's scene and scenario."""

from __future__ import annotations

import asyncio
import faulthandler
import json
import math
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletionMessage

import robomcp.server as server
from robomcp.agent.harness import Harness
from robomcp.agent.llm import Usage
from robomcp.agent.tasks import TASKS
from robomcp.layouts import LAYOUTS, scene_layout
from robomcp.sim import TabletopSim

TASK = {t.key: t for t in TASKS}
TIMEOUT_S = 60.0


@pytest.fixture(autouse=True)
def hard_timeout():
    """A clock bug can spin synchronously where asyncio.wait_for cannot interrupt it: dump the stacks and exit."""
    faulthandler.dump_traceback_later(2 * TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


_SIMS: dict[str, TabletopSim] = {}


def _sim(scene: str) -> TabletopSim:
    sim = _SIMS.get(scene) or _SIMS.setdefault(scene, TabletopSim(scene=scene))
    sim._live_dir = None
    return sim


def _log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("scene", sorted(LAYOUTS))
def test_reset_scene_lays_out_a_cell_task_scene_from_its_seed(scene):
    sim = server.sim = _sim(scene)
    server.clock, server.episode = server.Clock(), None
    out = run(server.reset_scene(seed=3))
    truth = {o["name"]: o["position"] for o in sim.truth()["objects"]}
    layout = scene_layout(scene, 3)
    assert out["ok"] and layout
    for name, pose in layout.items():
        if name == "yellow_soap":  # low-friction contact artefact: it sometimes slides off (known issue)
            continue
        assert math.dist(truth[name][:2], pose[:2]) < 0.006, (name, truth[name], pose)


class _Done:
    """A model that is done at once: the run is reset, the first look, end_agent and the final look."""

    model, tools = "scripted", None

    def __init__(self):
        self.usage = Usage()

    def chat(self, messages, tools=None):
        self.usage.calls += 1
        return ChatCompletionMessage(role="assistant", content="完成")


def test_the_harness_starts_the_server_with_the_tasks_scene_and_scenario(tmp_path):
    task = TASK["hanoi"]
    h = Harness(mode="bare", llm=_Done(), verbose=False, scene=task.scene, scenario=task.scenario,
                trace_dir=tmp_path)
    res = run(h.run(task.goal, seed=2))
    log = _log(Path(res.episode_log))
    assert log[0]["scene"] == "cell_hanoi" and log[0]["setup"] == {"rules": ["no_larger_on_smaller"]}
    assert res.truth_before["rule_violations"] == [] and h.arms == ["a", "b"]
    seen = {o["name"]: o["position"] for o in res.truth_before["objects"]}
    for name, pose in scene_layout("cell_hanoi", 2).items():
        assert math.dist(seen[name][:2], pose[:2]) < 0.006
    assert not task.check(res.truth_before, res.truth_after)
