"""Use a rake to pull an out-of-reach item in."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robomcp.robot.primitives.pick_place import APPROACH_HEIGHT
from robomcp.robot.sim.types import GRIPPER_RELEASE, Arm, SkillError, Steps

if TYPE_CHECKING:
    from robomcp.robot.sim import TabletopSim

# Rake (probe hard2/b_rake.py): an L-shaped rake that rests on its head and a post (its rack); the arm grips the
# handle with the jaws closing across it (jaw yaw = radial + 90 deg), swings out at RAKE_HOVER_Z, lowers the head
# just past the item, and pulls it in along the radial line in 1 cm / 0.25 s steps until the item is RAKE_TARGET_R
# from the base (the tip then ends at r ~0.17: closer, the wrist camera mount hits the shoulder). The head's offset in
# the gripper is re-measured every step: with a fixed offset the rake turning in the jaws made it fail at lower jaw
# friction; re-measured, 15 / 15 at every friction tried.
RAKE_TARGET_R = 0.29
RAKE_IN_R = 0.19  # radius the rake is carried at while swinging between the rack and the item's bearing
RAKE_HOVER_Z = 0.10
RAKE_GAP_M = 0.012  # head centre this far beyond the item's far face (plus half the head) before it comes down
RAKE_CLEAR_M = 0.008  # head bottom over the item's top while reaching out
RAKE_SKIM_M = 0.002  # head bottom over the table while pulling
RAKE_STEP_M, RAKE_STEP_S = 0.01, 0.25
# The head pose comes from a wrist camera on a real arm. Modelled as the true pose plus seeded noise of at most this.
RAKE_HEAD_NOISE_M = 0.002


def _head_offset(sim: TabletopSim, arm: Arm) -> np.ndarray:
    """The rake head's centre relative to the tip, in the gripper's frame, as a wrist camera would measure it.
    NOT perception of the scene: modelled as the true pose plus seeded noise (at most RAKE_HEAD_NOISE_M)."""
    noise = sim.sensor_rng.normal(0.0, RAKE_HEAD_NOISE_M / 3, 3)
    noise *= min(1.0, RAKE_HEAD_NOISE_M / max(float(np.linalg.norm(noise)), 1e-9))
    head = sim.data.geom_xpos[sim.model.geom("rake_head").id] + noise
    return sim.gripper_rot(arm).T @ (head - sim.tip_position(arm))


def _tool_q(sim: TabletopSim, arm: Arm, point: np.ndarray, yaw: float, offset: np.ndarray) -> np.ndarray:
    """Joint angles that put a point held at `offset` (gripper frame, from the tip) at world `point`."""
    q = sim.solve_ik(point - sim.gripper_rot(arm) @ offset, yaw=yaw, arm=arm)
    for _ in range(3):  # the gripper's orientation depends on q: iterate
        q = sim.solve_ik(point - sim.gripper_rot(arm, q) @ offset, yaw=yaw, arm=arm)
    return q


def rake(sim: TabletopSim, arm: Arm, name: str) -> Steps:
    """Take the rake from its rack, reach past `name`, pull it in along the line to the arm's base until it is
    RAKE_TARGET_R away (where the arm can pick it), and put the rake back."""
    if "rake" not in sim.objects:
        raise SkillError("there is no rake in this scene", "unknown_object")
    if sim.gripper_holding(arm):
        raise SkillError("gripper is already holding an object; place it first", "already_holding")
    target = sim.perceived_state(name)
    local = arm.to_local(np.array(target.position))
    rc, th = float(np.hypot(*local[:2])), float(np.arctan2(local[1], local[0]))
    if rc < RAKE_TARGET_R + 0.02:
        raise SkillError(f"{name} is {rc:.2f} m from the arm: within reach, pick it", "in_reach")
    m = sim.model
    handle, head = m.geom("rake_handle").id, m.geom("rake_head").id
    # The rack is a fixture: where the rake rests is known from the cell, like a tote's position.
    jnt = m.body("rake").jntadr[0]
    home = m.qpos0[m.jnt_qposadr[jnt] : m.jnt_qposadr[jnt] + 7]
    hx, hy = float(home[0]), float(home[1])
    rack = arm.to_local(home[:3])
    phi = float(np.arctan2(rack[1], rack[0]))
    rack_r = float(np.hypot(*rack[:2]))
    yaw_rack, yaw_item = arm.yaw + phi + np.pi / 2, arm.yaw + th + np.pi / 2
    grip_z = float(home[2]) + 0.002
    head_half = m.geom_size[head]  # thickness along the handle, half-width, half-height
    item_half = sim.extent(name)[0]
    arm.touch_ok = "rake"
    # 1. take the rake off its rack, jaws across the handle
    yield from sim.set_gripper_steps(arm, True, opening=sim.jaw_opening(2 * float(m.geom_size[handle][1])))
    yield from sim.move_to_steps(arm, hx, hy, grip_z + APPROACH_HEIGHT, yaw=yaw_rack)
    yield from sim.move_to_steps(arm, hx, hy, grip_z, duration=0.8, yaw=yaw_rack)
    yield from sim.set_gripper_steps(arm, False)
    yield from sim.move_to_steps(arm, hx, hy, RAKE_HOVER_Z, duration=0.8, yaw=yaw_rack)
    if not sim.gripper_holding(arm):
        arm.touch_ok = None
        raise SkillError("grasp missed: the jaws closed on nothing; the rake is not on its rack", "grasp_missed")
    # 2. pull in, swing round to the item's bearing
    yield from sim.move_to_steps(arm, *arm.polar(RAKE_IN_R, phi, RAKE_HOVER_Z), duration=0.8, yaw=yaw_rack)
    yield from sim.move_to_steps(arm, *arm.polar(RAKE_IN_R, th, RAKE_HOVER_Z), duration=1.2, yaw=yaw_item)
    # 3. reach out over the item, head just beyond its far face; re-measure the head and correct
    r_out = rc + item_half + RAKE_GAP_M + float(head_half[0])
    over = target.position[2] + sim.half_height(name) + RAKE_CLEAR_M + float(head_half[2])
    for duration in (1.0, 0.5):
        q = _tool_q(sim, arm, arm.polar(r_out, th, over), yaw_item, _head_offset(sim, arm))
        yield from sim.move_joints_steps(arm, q, duration, retract=False)
    # 4. lower the head to just above the table
    skim = float(head_half[2]) + RAKE_SKIM_M
    q = _tool_q(sim, arm, arm.polar(r_out, th, skim), yaw_item, _head_offset(sim, arm))
    yield from sim.move_joints_steps(arm, q, 0.8, retract=False)
    # 5. pull it in along the radial line
    r_end = RAKE_TARGET_R + item_half + float(head_half[0])
    n = max(int(np.ceil((r_out - r_end) / RAKE_STEP_M)), 1)
    for i in range(1, n + 1):
        r = r_out + (r_end - r_out) * i / n
        q = _tool_q(sim, arm, arm.polar(r, th, skim), yaw_item, _head_offset(sim, arm))
        yield from sim.move_joints_steps(arm, q, RAKE_STEP_S, retract=False)
    # 6. lift, carry the rake back and set it on its rack
    tip = sim.tip_position(arm)
    r_tip = max(float(np.hypot(*arm.to_local(tip)[:2])), RAKE_IN_R)
    yield from sim.move_to_steps(arm, *arm.polar(r_tip, th, tip[2] + 0.025), duration=0.6, yaw=yaw_item)
    yield from sim.move_to_steps(arm, *arm.polar(RAKE_IN_R, th, RAKE_HOVER_Z), duration=0.8, yaw=yaw_item)
    yield from sim.move_to_steps(arm, *arm.polar(RAKE_IN_R, phi, RAKE_HOVER_Z), duration=1.2, yaw=yaw_rack)
    yield from sim.move_to_steps(arm, *arm.polar(rack_r, phi, RAKE_HOVER_Z), duration=0.8, yaw=yaw_rack)
    yield from sim.move_to_steps(arm, hx, hy, grip_z + 0.002, duration=0.8, yaw=yaw_rack)
    yield from sim.set_gripper_steps(arm, True, opening=GRIPPER_RELEASE)
    yield from sim.move_to_steps(arm, hx, hy, RAKE_HOVER_Z, duration=0.6, yaw=yaw_rack)
    arm.touch_ok = None
    return True
