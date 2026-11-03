"""Weigh the held load from the arm's own joint torques (no force sensor)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

from robomcp.robot.sim.types import Arm, SkillError, Steps

if TYPE_CHECKING:
    from robomcp.robot.sim import TabletopSim

# Weighing by proprioception (scratchpad probe hard2/a_weight.py): payload = (actuator force - the arm's own gravity
# and bias forces) projected on the tip's vertical Jacobian, held still at a hover. Reads ~5% low (joint friction);
# a 50 g threshold told 20 g from 100 g in every trial at every position. Closer than WEIGH_MIN_R the shoulder's
# lever is short and a real servo's load reading is mostly friction, so the primitive refuses (too_close_to_weigh)
# instead of returning a number nobody should trust.
WEIGH_MIN_R = 0.25
WEIGH_NOISE_G = 3.0  # uniform sensor noise on top of the model-based estimate, seeded per episode
GRAVITY = 9.81


def payload_kg(sim: TabletopSim, arm: Arm) -> float:
    """Load in the gripper from the joint torques: (actuator force - bias force) of the shoulder lift, elbow and
    wrist flex, projected on the tip's vertical Jacobian. Needs only the arm's own model, no force sensor."""
    jac = np.zeros((3, sim.model.nv))
    mujoco.mj_jacSite(sim.model, sim.data, jac, None, arm.site)
    dofs = arm.dofs[1:4]
    jz = jac[2, dofs]
    tau = sim.data.actuator_force[arm.ctrl][1:4] - sim.data.qfrc_bias[dofs]
    return float(jz @ tau / (GRAVITY * (jz @ jz)))


def weigh(sim: TabletopSim, arm: Arm) -> Steps:
    """Hold still for a second and estimate the held load in grams (proprioception, plus seeded sensor noise)."""
    if not sim.gripper_holding(arm):
        raise SkillError("weigh needs an object in the gripper; pick one first", "not_holding")
    r = float(np.hypot(*arm.to_local(sim.tip_position(arm))[:2]))
    if r < WEIGH_MIN_R:
        raise SkillError(f"too close to weigh: the load is {r:.2f} m from the arm's base; move it at least "
                         f"{WEIGH_MIN_R} m out (move_to) and weigh again", "too_close_to_weigh")
    yield from sim.settle_steps(150)
    reads = []
    for i in range(50):  # average over the last quarter second
        yield i
        reads.append(payload_kg(sim, arm))
    return round(float(np.mean(reads)) * 1000 + float(sim.sensor_rng.uniform(-WEIGH_NOISE_G, WEIGH_NOISE_G)), 1)
