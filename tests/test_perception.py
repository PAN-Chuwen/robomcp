"""Camera perception: estimates from RGB-D, hidden objects are absent, sensor error is seeded."""

from __future__ import annotations

import numpy as np
import pytest

from robomcp.robot.perception import CameraPerception, make_perception
from robomcp.robot.primitives.pick_place import APPROACH_HEIGHT
from robomcp.robot.sim import TabletopSim

LAYOUT = {"red_cube": (0.20, 0.08), "green_cube": (0.24, -0.02), "blue_cube": (0.18, -0.09)}


@pytest.fixture(scope="module")
def sim():
    return TabletopSim()


def _errors_mm(sim):
    seen = sim.perception.detect(sim)
    return {n: float(np.linalg.norm(p[:2] - sim.object_state(n).position[:2]) * 1000) for n, p in seen.items()}


@pytest.mark.parametrize("mode", ["seg-depth", "colour-depth"])
def test_camera_finds_every_cube_within_the_grasp_budget_from_the_look_pose(sim, mode):
    sim.perception = make_perception(mode)
    sim.reset(LAYOUT)
    sim.look_pose()
    errors = _errors_mm(sim)
    assert set(errors) == set(LAYOUT) and max(errors.values()) < 2.0
    assert all(d.visible_fraction > 0.9 for d in sim.perception.last.values())


def test_a_cube_under_the_hovering_gripper_is_not_reported_but_pick_uses_the_last_sighting(sim):
    sim.perception = make_perception("seg-depth")
    sim.reset(LAYOUT)
    sim.look_pose()
    sim.observe()
    x, y, z = sim.object_state("red_cube").position
    sim.move_to(x, y, z + APPROACH_HEIGHT)
    assert "red_cube" not in {o["name"] for o in sim.observe()["objects"]}
    assert sim.pick("red_cube") is True


def test_extrinsic_error_biases_every_estimate(sim):
    sim.reset(LAYOUT)
    sim.look_pose()
    sim.perception = make_perception("seg-depth", extrinsic=(0.004, 0.0, 0.0, 0.0))
    shifted = sim.perception.detect(sim)
    for n, p in shifted.items():
        assert p[0] - sim.object_state(n).position[0] == pytest.approx(0.004, abs=0.0015)


def test_depth_noise_is_reproducible_from_the_reset_seed(sim):
    sim.perception = make_perception("colour-depth", depth_noise_m=0.003)
    runs = []
    for _ in range(2):
        sim.reset(LAYOUT, seed=7)
        sim.look_pose()
        runs.append(sim.perception.detect(sim))
    assert all(np.array_equal(runs[0][n], runs[1][n]) for n in runs[0])


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown perception mode"):
        make_perception("lidar")
    assert isinstance(make_perception("seg-depth"), CameraPerception)
