"""Plain data and arm constants shared by the simulator's layers and the motion primitives."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MODEL_DIR = Path(__file__).parent.parent / "model"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_OPEN = 1.2
GRIPPER_CLOSED = -0.17
GRIPPER_RELEASE = 0.3  # partial opening used to let go of a placed object
# Jaw opening is close to linear in the joint: 4 mm at GRIPPER_CLOSED, 39 mm at 0.3, 100 mm at 1.2
# (scripts/probe_gripper.py). Pre-grasp opening = object width + this margin: fully open, the jaws hit the
# walls of the tote (6/6 picks out of the tote blocked) and neighbouring items.
GRASP_MARGIN_M = 0.016
# Closing on a 24 mm cube stalls the jaw near +0.08 rad; on nothing it reaches GRIPPER_CLOSED (scripts/probe_gripper.py).
GRIPPER_HOLDING_MIN = GRIPPER_CLOSED + 0.1
HOME_Q = np.array([0.0, -1.2, 1.1, 1.3, 0.0])
# Arm raised upright over its base: hides none of the workspace from the top camera (home hides 8 of 100 points).
LOOK_Q = np.array([0.0, -1.7, 0.2, 0.0, 0.0])
TRAY_NAME = "tray"
# Placement slots inside the tray, as fractions of its inner half-width (0.018 m in the 8 cm tray), diagonal pairs
# first so the open gripper does not brush a neighbouring cube.
TRAY_SLOTS = [(0.45, 0.45), (-0.45, -0.45), (0.45, -0.45), (-0.45, 0.45)]
SCENES = {"tabletop": "scene.xml", "kitting": "kitting.xml", "clutter": "clutter.xml", "cell": "cell.xml",
          "cell_weights": "cell_weights.xml", "cell_rake": "cell_rake.xml", "cell_drawer": "cell_drawer.xml",
          "cell_hanoi": "cell_hanoi.xml", "cell_bin": "cell_bin.xml",
          "cell_restock": "cell_restock.xml",
          "cell_tower": "cell_tower.xml", "cell_orders": "cell_orders.xml", "cell_contested": "cell_contested.xml"}
POSE_EVERY = 8  # physics steps between pose frames: 25 Hz at the 5 ms timestep
# A joint that ends a move this far from its target was stopped by something. Free moves end within
# 0.0007 rad, scraping a wall 0.0023 rad, a blocked approach 0.22-0.44 rad short.
TRACKING_LIMIT_RAD = 0.02
# Largest IK position residual a motion accepts: the grasp succeeds within ~6 mm of the cube centre.
IK_MAX_RESIDUAL_M = 0.004


@dataclass
class ObjectState:
    name: str
    position: tuple[float, float, float]
    in_tray: bool  # in a tray or tote (any of them, in scenes with several)
    lifted: bool
    container: str | None = None  # which tray or tote; reported only in scenes with more than one


@dataclass
class Drawer:
    """A body on a slide joint with a geom named `<body>_handle` (the post an arm grips)."""

    name: str
    qadr: int  # slide joint qpos address: how far open (m)
    handle: int  # handle geom id
    axis: np.ndarray  # world direction it opens in (unit, horizontal)
    travel: float  # fully open (m)


@dataclass
class Container:
    """A tray or tote: a body with a floor geom named `<body>_floor` (and walls)."""

    name: str
    body: int
    half: float  # inner half-width
    floor_z: float  # top of the floor
    wall_z: float  # top of the walls


class SkillError(RuntimeError):
    """A motion could not be carried out. `code` names the cause for harnesses and evals:

    unknown_object, not_detected, already_holding, not_holding, grasp_missed, dropped,
    tray_full, unreachable (no IK solution within IK_MAX_RESIDUAL_M), blocked (the arm stalled),
    arm_busy (a motion was started on an arm that is still running one), unknown_arm.
    Drawers: holding_handle (any move but pull / release while the arm grips a handle: release first).
    Rules monitored in truth, not raised: setup {"rules": ["no_larger_on_smaller"]} records `rule_violations`.
    place_on: invalid_target (onto the object in the gripper). weigh: too_close_to_weigh (nearer than WEIGH_MIN_R).
    rake: in_reach (the item is near enough to pick).
    """

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


Steps = Generator[int, None, Any]  # a motion: yields once per physics step it needs, returns its result


@dataclass
class Arm:
    """One SO-101 in the scene. Single-arm scenes include so101.xml unprefixed: one arm, key "a", prefix "".
    Multi-arm scenes attach it with prefixes "a_", "b_", ...: keys "a", "b", ... The base pose comes from the
    model (the world pose of the arm's base body); IK targets are taken into this frame."""

    key: str
    prefix: str
    base: np.ndarray  # world position of the base body
    yaw: float  # heading of the base body about world z (rad)
    qadr: list[int]  # qpos addresses of ARM_JOINTS
    grip_qadr: int
    ctrl: slice  # this arm's 5 joint actuators
    grip_ctrl: int  # its gripper actuator
    site: int  # gripperframe site id
    bodies: set[int]  # base and everything below it (contact monitor, camera self-filter)
    dofs: list[int] = field(default_factory=list)  # dof addresses of ARM_JOINTS (qvel / forces; differ from qadr)
    touch_ok: str | None = None  # the object this arm's current motion grasps or carries (not a contact to report)
    handle: str | None = None  # the drawer whose handle this arm grips (grip_handle .. release)

    def to_local(self, p: np.ndarray) -> np.ndarray:
        """World point → this arm's base frame."""
        if self.yaw == 0.0 and not self.base.any():
            return p  # base at the origin (every single-arm scene): targets pass through untouched, bit for bit
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        d = p - self.base
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def radial(self, p: np.ndarray) -> np.ndarray:
        """Horizontal unit vector from the arm's base towards p (world)."""
        v = np.array([p[0] - self.base[0], p[1] - self.base[1], 0.0])
        return v / np.linalg.norm(v)

    def polar(self, r: float, th: float, z: float) -> np.ndarray:
        """World point at radius r and bearing th (rad, in the arm's frame) from the arm's base, height z."""
        a = self.yaw + th
        return np.array([self.base[0] + r * np.cos(a), self.base[1] + r * np.sin(a), z])


@dataclass
class Job:
    """A motion running on one arm under the lockstep scheduler (`TabletopSim.start`). When `done`, either
    `result` holds the motion's return value or `error` the SkillError it raised."""

    arm: str
    skill: str  # the primitive's name (kept as `skill`: it appears in logged messages)
    args: tuple
    start_step: int
    steps: Steps = field(repr=False)
    done: bool = False
    end_step: int | None = None
    result: Any = None
    error: SkillError | None = None

    def outcome(self) -> Any:
        """The motion's return value; raises its SkillError if it failed."""
        if self.error is not None:
            raise self.error
        return self.result
