"""Skills judge their own success from proprioception, not from ground truth."""

from __future__ import annotations

import pytest

from robomcp.robot.sim import SkillError, TabletopSim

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


def _perceived_off_by(sim, monkeypatch, dx, dy):
    real = sim.perceived_state

    def off(name):  # a perception error well beyond the ~6 mm grasp tolerance
        s = real(name)
        s.position = (s.position[0] + dx, s.position[1] + dy, s.position[2])
        return s

    monkeypatch.setattr(sim, "perceived_state", off)


def test_pick_beside_the_cube_reports_missed_grasp(sim, monkeypatch):
    sim.reset(LAYOUT)
    _perceived_off_by(sim, monkeypatch, 0.0, 0.05)  # the jaws close on empty table
    with pytest.raises(SkillError, match="grasp missed") as e:
        sim.pick("red_cube")
    assert e.value.code == "grasp_missed"


def test_pick_onto_the_cube_reports_blocked_from_joint_lag(sim, monkeypatch):
    sim.reset(LAYOUT)
    _perceived_off_by(sim, monkeypatch, 0.03, 0.0)  # a jaw comes down on top of the cube and the arm stalls
    with pytest.raises(SkillError) as e:
        sim.pick("red_cube")
    assert e.value.code == "blocked" and "shoulder_lift" in str(e.value)
    assert sim.take_events()["tracking_error_rad"] > 0.02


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


def test_ik_reaches_within_the_grasp_budget_or_refuses(sim):
    sim.reset(LAYOUT)
    sim.take_events()
    sim.solve_ik([0.30, 0.15, 0.08])  # a target the old orientation weight missed by several mm
    assert sim.take_events()["ik_residual_mm"] <= 4.0
    with pytest.raises(SkillError) as e:
        sim.solve_ik([0.60, 0.0, 0.05])  # beyond the arm's reach
    assert e.value.code == "unreachable"


def test_arm_contacts_are_recorded_but_not_the_grasped_object():
    sim = TabletopSim()
    sim.reset(LAYOUT)
    sim.pick("red_cube")
    assert all(c["other"] != "red_cube" for c in sim.take_events()["contacts"])
    sim.place_in_tray()
    touched = {c["other"] for c in sim.take_events()["contacts"]}
    assert "tray" in touched  # the moving jaw rubs the tray wall on release (scripts/probe_obstacle.py)


def test_place_reports_dropped_when_the_object_slips_out_on_the_way(sim):
    sim.reset(LAYOUT)
    sim.pick("red_cube")
    move = sim.move_to_steps  # skills move through step generators

    def slip_then_move(*a, **k):  # the cube falls out during the transfer to the target
        sim.data.ctrl[5] = 1.2
        sim._settle(80)
        sim.data.ctrl[5] = -0.17
        sim._settle(80)
        return (yield from move(*a, **k))

    sim.move_to_steps = slip_then_move
    try:
        with pytest.raises(SkillError) as e:
            sim.place_in_tray()
    finally:
        sim.move_to_steps = move
    assert e.value.code == "dropped"
