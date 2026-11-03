"""Clutter scene: a cup hides an item from the camera, a tall box behind an item blocks the jaw; clearing the way
first solves the order, retrying blindly does not (scripts/probe_clutter.py)."""

from __future__ import annotations

import asyncio
import math

import pytest

import robomcp.server.app as server
from robomcp.eval.tasks import TASKS
from robomcp.robot.perception import make_perception
from robomcp.robot.sim import TabletopSim

TASK = {t.key: t for t in TASKS}


@pytest.fixture
def clutter():
    sim = server.env.sim = TabletopSim(scene="clutter")
    sim._live_dir = None
    sim.perception = make_perception("colour-depth")
    server.env.episode = None
    yield sim
    server.env.sim = TabletopSim()


def _call(name, **args):
    return asyncio.run(getattr(server, name)(**args))


def _free_spot(scene: dict) -> tuple[float, float]:
    pts = [o["position"] for o in scene["objects"]]
    return next((x, y) for x in (0.30, 0.27, 0.24) for y in (-0.16, -0.12, -0.08, -0.04, 0.0)
                if all(math.dist((x, y), p[:2]) > 0.06 for p in pts))


def _clear_then_pack(cover: str, item: str) -> None:
    x, y = _free_spot(_call("get_scene"))
    assert _call("pick", object_name=cover)["ok"]
    assert _call("place_at", x=x, y=y)["ok"]
    _call("get_scene")
    assert _call("pick", object_name=item)["ok"]
    assert _call("place_in_tray")["ok"]


def test_a_covered_item_is_absent_until_the_cover_is_lifted(clutter):
    clutter.setup = TASK["hidden"].scenario["setup"]
    _call("reset_scene", seed=1)
    cup, cube = clutter.object_state("cyan_cup").position, clutter.object_state("blue_cube").position
    assert math.dist(cup[:2], cube[:2]) < 0.003
    assert "blue_cube" not in {o["name"] for o in _call("get_scene")["objects"]}
    assert _call("pick", object_name="blue_cube")["error"] == "not_detected"
    before = clutter.truth()
    _clear_then_pack("cyan_cup", "blue_cube")
    assert TASK["hidden"].check(before, clutter.truth())


def test_a_box_behind_an_item_blocks_the_jaw_and_must_be_moved_first(clutter):
    clutter.setup = TASK["unblock"].scenario["setup"]
    _call("reset_scene", seed=1)
    cube, box = clutter.object_state("red_cube").position, clutter.object_state("purple_box").position
    assert math.dist(cube[:2], box[:2]) == pytest.approx(0.035, abs=0.002)
    assert math.hypot(*box[:2]) > math.hypot(*cube[:2])  # behind, seen from the base
    before = clutter.truth()
    _call("get_scene")
    assert _call("pick", object_name="red_cube")["error"] == "blocked"
    _call("reset_scene", seed=1)
    _clear_then_pack("purple_box", "red_cube")
    assert TASK["unblock"].check(before, clutter.truth())


def test_retrying_past_the_box_knocks_it_over_or_stays_blocked(clutter):
    clutter.setup = TASK["unblock"].scenario["setup"]
    _call("reset_scene", seed=1)
    before = clutter.truth()
    for _ in range(3):
        _call("get_scene")
        if _call("pick", object_name="red_cube")["ok"]:
            _call("place_in_tray")
            break
    assert not TASK["unblock"].check(before, clutter.truth())


def test_a_stalled_pick_backs_off_and_leaves_the_box_standing(clutter):
    # Moving on from where the jaw stopped swept it sideways through the box: 7 / 10 knocked over before back-off.
    clutter.setup = TASK["unblock"].scenario["setup"]
    for seed in (1, 3, 4):
        _call("reset_scene", seed=seed)
        _call("get_scene")
        assert _call("pick", object_name="red_cube")["error"] == "blocked"
        _call("get_scene")  # the arm moves to its look pose
        assert clutter.object_state("purple_box").position[2] > 0.03
