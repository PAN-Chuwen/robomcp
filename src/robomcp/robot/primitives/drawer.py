"""Drawers: grip a handle post, pull it along, let go."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robomcp.robot.sim.types import GRIPPER_RELEASE, Arm, SkillError, Steps

if TYPE_CHECKING:
    from robomcp.robot.sim import TabletopSim

# Drawers (docs/multi-arm-plan.md scenario 3; probes artic/probe_drawer_open.py, probe_drawer_collab.py). The jaws
# meet ~12.5 mm base-side of the tip site, so the tip aims 7.5 mm past the post, closes, and then relaxes its command
# onto the pose the grasp left it in (otherwise it keeps fighting the fixed handle). Pulls move the grasp centre along
# a straight line in waypoints of ~2 cm / 0.5 s (7.5 cm in 4). Letting go = open AND lift above the post: opening alone
# still hooked it (drawer held at 5.9-7.1 cm).
HANDLE_GRIP_Z = 0.035
HANDLE_AIM_M = 0.0075
JAW_CENTRE_M = 0.0125
PULL_STEP_M, PULL_STEP_S = 0.019, 0.5
RELEASE_LIFT_Z = (0.10, 0.09, 0.08)


def grip_handle(sim: TabletopSim, arm: Arm, name: str) -> Steps:
    """Close the jaws on a drawer's handle post and hold it."""
    if name not in sim.drawers:
        raise SkillError(f"unknown drawer {name!r}, drawers: {sorted(sim.drawers)}", "unknown_object")
    if sim.gripper_holding(arm):
        raise SkillError("gripper is already holding something; put it down first", "already_holding")
    post = sim.data.geom_xpos[sim.drawers[name].handle].copy()
    post[2] = HANDLE_GRIP_Z
    aim = post + HANDLE_AIM_M * arm.radial(post)
    arm.touch_ok = name
    yield from sim.set_gripper_steps(arm, True, opening=GRIPPER_RELEASE)
    yield from sim.move_to_steps(arm, *(aim + [0, 0, 0.06]))
    yield from sim.move_to_steps(arm, *aim, duration=0.8)
    yield from sim.set_gripper_steps(arm, False)
    sim.data.ctrl[arm.ctrl] = sim.data.qpos[arm.qadr]  # comply: hold where the grasp left the arm
    yield from sim.settle_steps(40)
    if not sim.gripper_holding(arm):
        arm.touch_ok = None
        raise SkillError(f"grasp missed: the jaws closed fully at the {name} handle", "grasp_missed")
    arm.handle = name
    return True


def pull(sim: TabletopSim, arm: Arm, dx: float, dy: float) -> Steps:
    """Move the gripped handle (dx, dy) metres in a straight line (world frame), in short waypoints."""
    if arm.handle is None:
        raise SkillError("pull needs a gripped handle; grip_handle first", "not_holding")
    if not sim.gripper_holding(arm):
        raise SkillError(f"the {arm.handle} handle slipped out of the jaws", "dropped")
    start = sim.data.geom_xpos[sim.drawers[arm.handle].handle].copy()
    start[2] = HANDLE_GRIP_Z
    d = np.array([dx, dy, 0.0])
    n = max(int(np.ceil(np.linalg.norm(d) / PULL_STEP_M)), 1)
    for i in range(1, n + 1):
        g = start + d * i / n
        # stalling (pulling past the end stop, against the cabinet) leaves the arm holding where it stopped
        yield from sim.move_to_steps(arm, *(g + JAW_CENTRE_M * arm.radial(g)), duration=PULL_STEP_S, retract=False)
    return True


def release(sim: TabletopSim, arm: Arm) -> Steps:
    """Let go of the gripped handle: open, then lift the jaws clear above the post (a spring drawer shuts)."""
    if arm.handle is None:
        raise SkillError("release lets go of a gripped drawer handle; use place to put an object down",
                         "not_holding")
    sim.data.ctrl[arm.grip_ctrl] = GRIPPER_RELEASE
    yield from sim.settle_steps(20)
    tip = sim.tip_position(arm)
    arm.handle = None
    for z in RELEASE_LIFT_Z:  # straight up; lower if the highest is out of reach here
        try:
            sim.solve_ik([tip[0], tip[1], z], arm=arm)
        except SkillError:
            continue
        yield from sim.move_to_steps(arm, tip[0], tip[1], z, duration=0.5)
        break
    arm.touch_ok = None
    return True
