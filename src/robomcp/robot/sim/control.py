"""Control: moving one arm. IK, joint-space moves that notice when something stops them, the gripper.

These are the building blocks every motion primitive (robomcp.robot.primitives) is made of. Each move is a step generator
taking an Arm, so the scheduler above can run several arms on one clock.
"""

from __future__ import annotations

import mink
import mujoco
import numpy as np

from robomcp.robot.sim.types import (ARM_JOINTS, GRASP_MARGIN_M, GRIPPER_CLOSED, GRIPPER_OPEN, GRIPPER_RELEASE, HOME_Q,
                               IK_MAX_RESIDUAL_M, TRACKING_LIMIT_RAD, Arm, SkillError, Steps)
from robomcp.robot.sim.world import World


class Control(World):
    # ------------------------------------------------------------- kinematics

    def solve_ik(self, position, yaw: float | None = None, iters: int = 300,
                 arm: str | Arm | None = None) -> np.ndarray:
        """Joint angles that put the arm's gripper tip at world `position`, pointing straight down.

        The target is taken into the arm's base frame and solved on the bare so101 model, so every arm shares one
        IK model. `yaw` is the jaw heading in the world; by default it points away from the arm's base."""
        a = self._arm(arm)
        position = np.asarray(position, dtype=float)
        local = a.to_local(position)
        theta = np.arctan2(local[1], local[0]) if yaw is None else yaw - a.yaw
        x_axis = np.array([0.0, 0.0, -1.0])
        y_axis = np.array([-np.sin(theta), np.cos(theta), 0.0])
        rot = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        target = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), local)

        q = np.zeros(self._ik_model.nq)
        q[:5] = self.data.qpos[a.qadr]
        self._ik_config.update(q)
        # 5 DOF cannot hold "straight down" at every yaw; a low orientation weight trades a few degrees of tilt
        # for millimetres of position, which is what a grasp needs (0.2 left up to 9.9 mm, 0.05 leaves <= 5.5 mm).
        task = mink.FrameTask("gripperframe", "site", position_cost=1.0, orientation_cost=0.05)
        task.set_target(target)
        posture = mink.PostureTask(self._ik_model, cost=1e-3)
        posture.set_target(np.r_[HOME_Q, GRIPPER_OPEN])
        dt = 0.02
        for _ in range(iters):
            vel = mink.solve_ik(self._ik_config, [task, posture], dt, "daqp", damping=1e-3, limits=self._ik_limits)
            self._ik_config.integrate_inplace(vel, dt)
            err = task.compute_error(self._ik_config)
            if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 0.1:
                break
        pos_err = float(np.linalg.norm(task.compute_error(self._ik_config)[:3]))
        self._events["ik_residual_mm"] = max(self._events["ik_residual_mm"], round(pos_err * 1000, 2))
        if pos_err > IK_MAX_RESIDUAL_M:
            raise SkillError(f"target {np.round(position, 3).tolist()} is out of reach "
                             f"(closest {pos_err * 1000:.1f} mm away)", "unreachable")
        return self._ik_config.q[:5].copy()

    def gripper_rot(self, arm: Arm, q: np.ndarray | None = None) -> np.ndarray:
        """World rotation of the gripper body, now (q None) or at joint angles q (forward kinematics)."""
        if q is None:
            return self.data.xmat[self.model.body(arm.prefix + "gripper").id].reshape(3, 3).copy()
        d = self._fk_data
        d.qpos[:5] = q
        mujoco.mj_kinematics(self._ik_model, d)
        c, s = np.cos(arm.yaw), np.sin(arm.yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ d.body("gripper").xmat.reshape(3, 3)

    # ------------------------------------------------------------------ jaws

    @staticmethod
    def jaw_opening(width: float) -> float:
        """Gripper joint angle that opens the jaws to `width` (m) plus a margin."""
        q = GRIPPER_CLOSED + (width + GRASP_MARGIN_M - 0.004) / 0.096 * (GRIPPER_OPEN - GRIPPER_CLOSED)
        return float(np.clip(q, GRIPPER_RELEASE, GRIPPER_OPEN))

    def pre_grasp_opening(self, name: str) -> float:
        """Gripper joint angle that opens the jaws to the object's widest horizontal extent plus a margin."""
        return self.jaw_opening(2 * self.extent(name)[0])

    def set_gripper_steps(self, arm: Arm, open_: bool, opening: float = GRIPPER_OPEN) -> Steps:
        self.data.ctrl[arm.grip_ctrl] = opening if open_ else GRIPPER_CLOSED
        yield from self.settle_steps(120)

    # ----------------------------------------------------------------- moves

    def move_joints_steps(self, arm: Arm, q_target: np.ndarray, duration: float = 1.0, retract: bool = True) -> Steps:
        q_start = self.data.ctrl[arm.ctrl].copy()
        n = max(int(duration / self.model.opt.timestep), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)  # smoothstep
            self.data.ctrl[arm.ctrl] = q_start + s * (q_target - q_start)
            yield i
        yield from self.settle_steps(60)
        # Proprioception, as on a real arm: a joint left far behind its target was stopped by something.
        lag = np.abs(self.data.qpos[arm.qadr] - q_target)
        self._events["tracking_error_rad"] = max(self._events["tracking_error_rad"], round(float(lag.max()), 4))
        if lag.max() > TRACKING_LIMIT_RAD:
            joint = ARM_JOINTS[int(lag.argmax())]
            self.data.ctrl[arm.ctrl] = self.data.qpos[arm.qadr]  # hold where it stopped instead of pushing on
            yield from self.settle_steps(20)
            if retract:
                yield from self._back_off_steps(arm, q_start)
            raise SkillError(f"blocked: {joint} stopped {lag.max():.2f} rad short of its target; "
                             "something is in the way", "blocked")

    def _back_off_steps(self, arm: Arm, q_start: np.ndarray, duration: float = 0.6) -> Steps:
        """After a stall, go back the way the arm came, as a real arm retracts along its approach after contact.
        Moving on from where it stopped (to the look pose, say) swept the jaw sideways through the obstacle: a box
        behind the cube survived the stalled pick in 10 / 10 seeds and fell on the next move in 7 / 10."""
        q_from = self.data.qpos[arm.qadr].copy()
        n = max(int(duration / self.model.opt.timestep), 1)
        for i in range(1, n + 1):
            s = i / n
            self.data.ctrl[arm.ctrl] = q_from + s * s * (3 - 2 * s) * (q_start - q_from)
            yield i
        yield from self.settle_steps(40)

    def move_to_steps(self, arm: Arm, x: float, y: float, z: float, duration: float = 1.0,
                      retract: bool = True, yaw: float | None = None) -> Steps:
        """Tip to (x, y, z), pointing straight down. IK runs before the first step: an unreachable target moves
        nothing."""
        yield from self.move_joints_steps(arm, self.solve_ik([x, y, z], yaw=yaw, arm=arm), duration, retract)
