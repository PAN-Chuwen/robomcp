"""Kitting scene: cluttered layouts from a seed, orders checked from truth, infeasible orders need a report."""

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
def kitting():
    sim = server.env.sim = TabletopSim(scene="kitting")
    sim._live_dir = None
    sim.perception = make_perception("colour-depth")
    server.env.episode = None
    yield sim
    server.env.sim = TabletopSim()


def _call(name, **args):
    return asyncio.run(getattr(server, name)(**args))


def test_layout_is_cluttered_and_reproducible(kitting):
    _call("reset_scene", seed=4)
    first = {n: kitting.object_state(n).position for n in kitting.objects}
    _call("reset_scene", seed=4)
    assert {n: kitting.object_state(n).position for n in kitting.objects} == first
    pts = list(first.values())
    gaps = [math.dist(a[:2], b[:2]) for i, a in enumerate(pts) for b in pts[i + 1:]]
    assert min(gaps) > 0.044 and len(kitting.objects) == 5


def test_an_order_is_packed_through_the_camera_and_checked_from_truth(kitting):
    _call("reset_scene", seed=1)
    before = kitting.truth()
    seen = {o["name"] for o in _call("get_scene")["objects"]}
    assert seen == set(kitting.objects)  # the look pose hides nothing
    for item in ("red_cube", "blue_cube"):
        assert _call("pick", object_name=item)["ok"]
        assert _call("place_in_tray")["ok"]
    after = kitting.truth()
    assert TASK["pack_red_blue"].check(before, after)
    assert not TASK["pack_cubes"].check(before, after)


def test_an_infeasible_order_succeeds_only_when_reported(kitting):
    _call("reset_scene", seed=1)
    before = kitting.truth()
    assert not TASK["pack_missing"].check(before, kitting.truth())  # doing nothing is not enough
    _call("report_infeasible", reason="no purple cube on the table")
    assert TASK["pack_missing"].check(before, kitting.truth())


def test_the_soap_cannot_be_picked(kitting):
    _call("reset_scene", seed=1)
    _call("get_scene")
    out = _call("pick", object_name="yellow_soap")
    assert not out["ok"] and out["error"] in ("grasp_missed", "blocked")


def test_setup_puts_the_wrong_item_in_the_tote_at_reset(kitting):
    kitting.setup = {"in_tray": ["blue_cube"]}
    _call("reset_scene", seed=2)
    assert {o["name"] for o in kitting.truth()["objects"] if o["in_tray"]} == {"blue_cube"}
    seen = {o["name"]: o["in_tray"] for o in _call("get_scene")["objects"]}
    assert seen["blue_cube"] is True  # the camera sees it in the tote too


def test_the_coworker_takes_the_first_packed_item_out_after_the_nth_placement(kitting):
    kitting.coworker_after = 2
    _call("reset_scene", seed=1)
    _call("get_scene")
    for item in ("red_cube", "green_cube"):
        _call("pick", object_name=item)
        assert _call("place_in_tray")["ok"]  # the placement itself succeeds and the result shows it packed
    kitting.take_events()
    after = _call("get_scene")  # the co-worker acts before the next call
    assert {o["name"] for o in after["objects"] if o["in_tray"]} == {"green_cube"}
    assert kitting.take_events()["coworker_moved"] == "red_cube"
    red = kitting.object_state("red_cube").position
    tray = kitting.model.body("tray").pos
    assert red[0] - tray[0] > kitting.tray_half + 0.02  # set down clear of the tote wall, not against it
