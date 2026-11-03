"""Two arms in one cell: arms as objects, IK in each arm's frame, the lockstep scheduler, arm-arm contacts."""

from __future__ import annotations

import numpy as np
import pytest

from robomcp.robot.sim import HOME_Q, LOOK_Q, SkillError, TabletopSim

LENS = (0.275, 0.05)  # a staging spot both arms reach (docs/multi-arm-plan.md)


@pytest.fixture(scope="module")
def cell():
    sim = TabletopSim(scene="cell")
    sim._live_dir = None
    return sim


def test_cell_has_two_arms_facing_each_other_parked_upright(cell):
    cell.reset()
    a, b = cell.arms["a"], cell.arms["b"]
    assert (a.prefix, b.prefix) == ("a_", "b_")
    assert np.allclose(a.base, [0, 0, 0]) and a.yaw == 0.0
    assert np.allclose(b.base, [0.55, 0, 0]) and abs(b.yaw) == pytest.approx(np.pi)
    assert not a.bodies & b.bodies and not set(a.qadr) & set(b.qadr)
    for arm in (a, b):  # an idle arm parks at LOOK_Q in a multi-arm scene, out of the partner's way
        assert np.allclose(cell.data.qpos[arm.qadr], LOOK_Q, atol=0.02)
    truth = cell.truth()
    assert "gripper" not in truth and set(truth["grippers"]) == {"a", "b"}
    assert cell.take_events()["arm_contacts"] == []


def test_single_arm_scenes_keep_their_shape():
    sim = TabletopSim()
    assert list(sim.arms) == ["a"] and sim.arms["a"].prefix == ""
    assert np.allclose(sim.data.qpos[sim.arms["a"].qadr], HOME_Q, atol=0.02)
    assert "gripper" in sim.observe() and "grippers" not in sim.observe()
    assert "arm_contacts" not in sim.take_events()


@pytest.mark.parametrize("point,reaches", [((0.16, 0.18, 0.04), "a"), ((0.44, 0.18, 0.04), "b")])
def test_ik_reaches_its_own_region_and_not_the_others(cell, point, reaches):
    cell.reset()
    other = "b" if reaches == "a" else "a"
    q = cell.solve_ik(point, arm=reaches)
    assert q.shape == (5,)
    with pytest.raises(SkillError) as e:
        cell.solve_ik(point, arm=other)
    assert e.value.code == "unreachable"


def _run(cell, arm, skill, *args):
    job = cell.start(arm, skill, *args)
    cell.advance(until=job)
    return job.outcome()


def test_handover_through_the_lens_packs_the_cube(cell):
    cell.reset()
    cell.take_events()
    assert _run(cell, "a", "pick", "red_cube") is True  # red starts in A's region, out of B's reach
    _run(cell, "a", "place", *LENS)
    _run(cell, "a", "look_pose")
    assert np.hypot(*np.subtract(cell.object_state("red_cube").position[:2], LENS)) < 0.01
    assert _run(cell, "b", "pick", "red_cube") is True
    assert cell.held_object("b") == "red_cube" and cell.held_object("a") is None
    _run(cell, "b", "place_in_tray")  # the tote is in B's region, out of A's reach
    assert cell.object_state("red_cube").in_tray
    assert cell.take_events()["arm_contacts"] == []


def _together(cell):
    """A and B start a move at the same step; their tip positions after every tick."""
    cell.reset()
    ja = cell.start("a", "move_to", 0.20, 0.10, 0.08)
    jb = cell.start("b", "move_to", 0.36, -0.10, 0.08)
    tips = []
    while cell.jobs:
        cell.advance(max_steps=1)
        tips.append(np.hstack([cell.tip_position("a"), cell.tip_position("b")]))
    assert ja.error is None and jb.error is None
    return ja, jb, np.array(tips)


def test_jobs_started_together_move_together_deterministically(cell):
    ja, jb, tips = _together(cell)
    assert ja.start_step == jb.start_step and ja.end_step == jb.end_step
    va = np.linalg.norm(np.diff(tips[:, :3], axis=0), axis=1)
    vb = np.linalg.norm(np.diff(tips[:, 3:], axis=0), axis=1)
    both = (va > 1e-4) & (vb > 1e-4)
    assert both.sum() > 0.9 * max((va > 1e-4).sum(), (vb > 1e-4).sum())  # the same ticks, not one after the other
    _, _, again = _together(cell)
    assert np.array_equal(tips, again)


def test_starting_a_second_job_on_a_busy_arm_fails(cell):
    cell.reset()
    job = cell.start("a", "go_home")
    with pytest.raises(SkillError) as e:
        cell.start("a", "look_pose")
    assert e.value.code == "arm_busy"
    with pytest.raises(SkillError) as e:
        cell.pick("red_cube", arm="a")  # a synchronous call joins the clock and is refused the same way
    assert e.value.code == "arm_busy"
    cell.start("b", "go_home")  # the other arm is free
    cell.advance("all")
    assert job.done and job.error is None and not cell.jobs


def test_synchronous_call_runs_alongside_running_jobs(cell):
    cell.reset()
    jb = cell.start("b", "move_to", 0.36, -0.10, 0.08)
    start = cell.step_count
    cell.move_to(0.20, 0.10, 0.08, arm="a")  # B keeps moving while A's call runs
    assert jb.done and jb.error is None and jb.end_step == cell.step_count > start


def test_arms_driven_into_the_same_spot_record_arm_contact(cell):
    cell.reset()
    cell.take_events()
    ja = cell.start("a", "move_to", 0.275, 0.0, 0.03)
    jb = cell.start("b", "move_to", 0.275, 0.0, 0.03)
    cell.advance("all")
    contacts = cell.take_events()["arm_contacts"]
    assert contacts and all(sorted(c["arms"]) == ["a", "b"] for c in contacts)
    assert all(c["bodies"][0].startswith("a_") and c["bodies"][1].startswith("b_") for c in contacts)
    assert max(c["peak_n"] for c in contacts) > 10
    assert {ja.error and ja.error.code, jb.error and jb.error.code} <= {"blocked", None}
