"""TabletopSim: the simulator as one object, with a synchronous call per motion primitive.

The synchronous calls (`pick`, `place_in_tray`, ...) run one primitive to completion and step physics in exactly the
order the single-arm code always did, so old episode logs replay. With other arms moving under the scheduler, a
synchronous call joins them on the shared clock.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robomcp.robot import primitives
from robomcp.robot.sim.disturbances import Disturbances
from robomcp.robot.sim.types import GRIPPER_OPEN


class TabletopSim(Disturbances):
    def run(self, skill: str, *args: Any, arm: str | None = None, **kwargs: Any) -> Any:
        """Run the motion primitive `skill` on `arm` (default: the first arm) to completion; its return value."""
        a = self._arm(arm)
        return self._run(a, skill, primitives.PRIMITIVES[skill](self, a, *args, **kwargs))

    def move_joints(self, q_target: np.ndarray, duration: float = 1.0, retract: bool = True,
                    arm: str | None = None) -> None:
        """Joint-space move (probes; not a tool)."""
        a = self._arm(arm)
        self._run(a, "move_joints", self.move_joints_steps(a, q_target, duration, retract))

    def move_to(self, x: float, y: float, z: float, duration: float = 1.0, retract: bool = True,
                arm: str | None = None) -> None:
        self.run("move_to", x, y, z, duration, retract, arm=arm)

    def set_gripper(self, open_: bool, opening: float = GRIPPER_OPEN, arm: str | None = None) -> None:
        self.run("set_gripper", open_, opening, arm=arm)

    def go_home(self, arm: str | None = None) -> None:
        self.run("go_home", arm=arm)

    def look_pose(self, arm: str | None = None) -> None:
        """Raise the arm out of the top camera's view (keeps holding whatever it holds)."""
        self.run("look_pose", arm=arm)

    def pick(self, name: str, arm: str | None = None) -> bool:
        return self.run("pick", name, arm=arm)

    def place(self, x: float, y: float, support_z: float = 0.0, arm: str | None = None) -> None:
        self.run("place", x, y, support_z, arm=arm)

    def place_in_tray(self, arm: str | None = None, tray: str | None = None) -> None:
        self.run("place_in_tray", tray, arm=arm)

    def place_on(self, name: str, arm: str | None = None) -> None:
        self.run("place_on", name, arm=arm)

    def weigh(self, arm: str | None = None) -> float:
        return self.run("weigh", arm=arm)

    def grip_handle(self, name: str, arm: str | None = None) -> bool:
        return self.run("grip_handle", name, arm=arm)

    def pull(self, dx: float, dy: float, arm: str | None = None) -> bool:
        return self.run("pull", dx, dy, arm=arm)

    def release(self, arm: str | None = None) -> bool:
        return self.run("release", arm=arm)

    def rake(self, name: str, arm: str | None = None) -> bool:
        return self.run("rake", name, arm=arm)
