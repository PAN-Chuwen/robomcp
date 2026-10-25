"""Skills judge their own success from proprioception, not from ground truth."""

from __future__ import annotations

import pytest

from robomcp.sim import SkillError, TabletopSim

LAYOUT = {"red_cube": (0.20, 0.06), "green_cube": (0.24, -0.08), "blue_cube": (0.15, -0.10)}


@pytest.fixture(scope="module")
def sim():
    return TabletopSim()


def test_pick_holds_object_by_gripper_signal(sim):
    sim.reset(LAYOUT)
    assert sim.pick("red_cube") is True
    assert sim.gripper_holding() and sim.held_object() == "red_cube"


def test_closing_on_nothing_is_not_holding(sim):
    sim.reset(LAYOUT)
    sim.move_to(0.20, -0.02, 0.02)
    sim.set_gripper(False)
    assert not sim.gripper_holding()


def test_pick_reports_missed_grasp(sim, monkeypatch):
    sim.reset(LAYOUT)
    real = sim.perceived_state

    def off_by_3cm(name):  # a perception error well beyond the ~6 mm grasp tolerance
        s = real(name)
        s.position = (s.position[0] + 0.03, s.position[1], s.position[2])
        return s

    monkeypatch.setattr(sim, "perceived_state", off_by_3cm)
    with pytest.raises(SkillError, match="grasp missed"):
        sim.pick("red_cube")


def test_place_with_empty_gripper_fails_before_moving(sim):
    sim.reset(LAYOUT)
    before = sim.tip_position()
    with pytest.raises(SkillError, match="pick one first"):
        sim.place_in_tray()
    assert (sim.tip_position() == before).all()


def test_pose_track_follows_the_motion_and_ends_at_the_current_pose():
    sim = TabletopSim()
    assert sim.take_pose_frames() == []  # not tracking until asked
    sim.track_poses()
    sim.reset(LAYOUT)
    sim.take_pose_frames()
    sim.pick("red_cube")
    frames = sim.take_pose_frames()
    width = 1 + 7 * len(sim.pose_bodies)
    assert len(frames) > 25 and all(len(f) == width for f in frames)
    assert [f[0] for f in frames] == sorted(f[0] for f in frames)
    red = sim.pose_bodies.index("red_cube")
    z = [f[1 + 7 * red + 2] for f in frames]
    assert z[0] < 0.015 < 0.05 < z[-1]  # the cube was lifted during the pick
    assert z[-1] == pytest.approx(float(sim.data.xpos[sim.model.body("red_cube").id][2]), abs=1e-4)
    assert len(sim.take_pose_frames()) == 1  # drained: only the closing snapshot is left
