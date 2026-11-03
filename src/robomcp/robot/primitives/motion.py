"""Plain arm motions: move the tip, open or close the jaws, go to a named pose."""

from __future__ import annotations

from typing import TYPE_CHECKING

from robomcp.robot.sim.types import GRIPPER_OPEN, HOME_Q, LOOK_Q, Arm, Steps

if TYPE_CHECKING:
    from robomcp.robot.sim import TabletopSim


def move_to(sim: TabletopSim, arm: Arm, x: float, y: float, z: float, duration: float = 1.0, retract: bool = True,
            yaw: float | None = None) -> Steps:
    """Tip to (x, y, z), pointing straight down."""
    yield from sim.move_to_steps(arm, x, y, z, duration, retract, yaw)


def set_gripper(sim: TabletopSim, arm: Arm, open_: bool, opening: float = GRIPPER_OPEN) -> Steps:
    yield from sim.set_gripper_steps(arm, open_, opening)


def go_home(sim: TabletopSim, arm: Arm) -> Steps:
    yield from sim.move_joints_steps(arm, HOME_Q, 1.2)


def look_pose(sim: TabletopSim, arm: Arm) -> Steps:
    """Raise the arm upright over its base, out of the top camera's view (keeps holding whatever it holds)."""
    yield from sim.move_joints_steps(arm, LOOK_Q, 1.2)
