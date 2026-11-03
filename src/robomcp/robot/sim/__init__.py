"""MuJoCo tabletop simulation of one or more SO-101 arms.

Layers, each a file, each calling only the ones above it in this list:
- types.py: plain data (Arm, Job, ObjectState, SkillError, ...) and the arm's constants.
- world.py: World. What is in the scene and what is true about it: arms, trays, drawers, reset, observation (through
  perception) vs truth (scoring and replay only), task rules, ground-truth events, pose track, rendering, physics steps.
- control.py: Control. Moving one arm: IK, joint moves that detect a stall, the gripper.
- scheduler.py: Scheduler. Several arms on one physics clock, deterministically.
- disturbances.py: Disturbances. The scenario's scripted trouble: slips, a co-worker, an item sliding away.
- tabletop.py: TabletopSim. The whole simulator, plus a synchronous call per motion primitive.

The motion primitives themselves (pick, place, rake, ...) live in robomcp.robot.primitives; the tools the model calls are
listed in robomcp.server.tools and served by robomcp.server.
"""

from robomcp.robot.sim.tabletop import TabletopSim
from robomcp.robot.sim.types import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, GRIPPER_RELEASE, HOME_Q, LOOK_Q, MODEL_DIR,
                               POSE_EVERY, SCENES, Arm, Job, ObjectState, SkillError, Steps)

__all__ = ["ARM_JOINTS", "GRIPPER_CLOSED", "GRIPPER_OPEN", "GRIPPER_RELEASE", "HOME_Q", "LOOK_Q", "MODEL_DIR",
           "POSE_EVERY", "SCENES", "Arm", "Job", "ObjectState", "SkillError", "Steps", "TabletopSim"]
