"""MuJoCo tabletop simulation of one or more SO-101 arms with pick/place skills.

Skills are step generators: each sets an arm's controls and yields once per physics step, so a lockstep scheduler
(`start` / `advance`) can move several arms on one clock. The synchronous methods (`pick`, `place_in_tray`, ...)
run one skill to completion and step physics in exactly the order the single-arm code always did.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mink
import mujoco
import numpy as np
from PIL import Image

from robomcp.perception import Perception, make_perception

# MuJoCo's default warning handler appends to MUJOCO_LOG.TXT in the working directory, and depth rendering warns
# on every frame here (ARB_clip_control unavailable). Run from the repo, that file kept changing and made
# `next dev` recompile and reload the open page thousands of times. Route warnings to logging instead.
mujoco.set_mju_user_warning(lambda msg: logging.getLogger("robomcp.mujoco").debug(msg))

MODEL_DIR = Path(__file__).parent / "model"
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
APPROACH_HEIGHT = 0.07  # hover height above a target before descending
TRAY_NAME = "tray"
# Placement slots inside the 8 x 8 cm tray (offsets from its centre), diagonal pairs first so the
# open gripper does not brush a neighbouring cube.
# Release with the tip this far above the object's resting height (a 24 mm cube: tip at 15 mm on the table,
# 19 mm on the 4 mm tray floor); higher drops make objects tumble.
RELEASE_GAP = 0.003
# Placement slots inside the tray, as fractions of its inner half-width (0.018 m in the 8 cm tray).
TRAY_SLOTS = [(0.45, 0.45), (-0.45, -0.45), (0.45, -0.45), (-0.45, 0.45)]
SCENES = {"tabletop": "scene.xml", "kitting": "kitting.xml", "clutter": "clutter.xml", "cell": "cell.xml",
          "cell_weights": "cell_weights.xml", "cell_rake": "cell_rake.xml", "cell_drawer": "cell_drawer.xml",
          "cell_hanoi": "cell_hanoi.xml", "cell_bin": "cell_bin.xml",
          "cell_restock": "cell_restock.xml",
          "cell_tower": "cell_tower.xml", "cell_orders": "cell_orders.xml", "cell_contested": "cell_contested.xml"}
# Skills the lockstep scheduler can start (TabletopSim.start): each has a `<name>_steps` generator.
SKILLS = {"pick", "place", "place_in_tray", "move_to", "set_gripper", "go_home", "look_pose",
          "grip_handle", "pull", "release", "place_on", "weigh", "rake"}
# What an arm gripping a drawer handle may still do; anything else would drag the drawer (SkillError holding_handle).
HANDLE_SKILLS = {"pull", "release", "set_gripper", "grip_handle"}
POSE_EVERY = 8  # physics steps between pose frames: 25 Hz at the 5 ms timestep
# A joint that ends a move this far from its target was stopped by something. Free moves end within
# 0.0007 rad, scraping a wall 0.0023 rad, a blocked approach 0.22-0.44 rad short.
TRACKING_LIMIT_RAD = 0.02
# Largest IK position residual a skill accepts: the grasp succeeds within ~6 mm of the cube centre.
IK_MAX_RESIDUAL_M = 0.004

# Cell rules (multi-arm scenes only; single-arm scenes keep the old skills so their episode logs replay). The jaws
# close along the base -> target line and the fixed jaw sits ~20 mm base-side of the tip site: with the tip on the
# centre of a 34 mm block it cleared the block by 3 mm and stalled (Hanoi 34/28/22 with a centred grasp: 0 / 10). The
# grasp point shifts along that line so both jaws clear the block by JAW_CLEAR_M (jaw gap = width + 16 mm); for the
# 24 mm cube the shift is zero. Items are carried 2 cm over the tallest thing on the table (probe hard1/hanoi.py,
# "low hover": 4 blocks 10 / 10), never lower than the old approach height, and as high as reachable at most.
FIXED_JAW_M = 0.020
JAW_CLEAR_M = 0.008
CARRY_CLEAR_M = 0.02
# setup.slide_back (relay_slip): the staged item slides at least 4 cm toward the arm that put it down and on until it
# is this far from the other arm's base, just outside its 0.35 m ring, so the partner's pick fails as unreachable.
SLIDE_MIN_M, SLIDE_OUT_M, SLIDE_KEEP_M = 0.04, 0.37, 0.15
# Stacking (docs/multi-arm-plan.md): carry the object over a stack at min(stack top + 0.094, 0.138). The fixed
# 0.082 hover failed level 4 in 10 / 10 (the carried cube swept the stack); adaptive: 2-5 cubes 10 / 10, lean <= 1.1 deg.
# 0.138 is just under the highest top-down tip (0.142).
STACK_HOVER_ABOVE_M = 0.094
MAX_HOVER_Z = 0.138
# Weighing by proprioception (scratchpad probe hard2/a_weight.py): payload = (actuator force - the arm's own gravity
# and bias forces) projected on the tip's vertical Jacobian, held still at a hover. Reads ~5% low (joint friction);
# a 50 g threshold told 20 g from 100 g in every trial at every position. Closer than WEIGH_MIN_R the shoulder's
# lever is short and a real servo's load reading is mostly friction, so the skill refuses (too_close_to_weigh)
# instead of returning a number nobody should trust.
WEIGH_MIN_R = 0.25
WEIGH_NOISE_G = 3.0  # uniform sensor noise on top of the model-based estimate, seeded per episode
GRAVITY = 9.81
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
    """A skill could not be executed. `code` names the cause for harnesses and evals:

    unknown_object, not_detected, already_holding, not_holding, grasp_missed, dropped,
    tray_full, unreachable (no IK solution within IK_MAX_RESIDUAL_M), blocked (the arm stalled),
    arm_busy (a skill was started on an arm that is still running one), unknown_arm.
    Drawers: holding_handle (any move but pull / release while the arm grips a handle: release first).
    Rules monitored in truth, not raised: setup {"rules": ["no_larger_on_smaller"]} records `rule_violations`.
    place_on: invalid_target (onto the object in the gripper). weigh: too_close_to_weigh (nearer than WEIGH_MIN_R).
    rake: in_reach (the item is near enough to pick).
    """

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


Steps = Generator[int, None, Any]  # a skill's motion: yields once per physics step it needs, returns its result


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
    touch_ok: str | None = None  # the object this arm's current skill grasps or carries (not a contact to report)
    handle: str | None = None  # the drawer whose handle this arm grips (grip_handle .. release)

    def to_local(self, p: np.ndarray) -> np.ndarray:
        """World point → this arm's base frame."""
        if self.yaw == 0.0 and not self.base.any():
            return p  # base at the origin (every single-arm scene): targets pass through untouched, bit for bit
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        d = p - self.base
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


@dataclass
class Job:
    """A skill running on one arm under the lockstep scheduler (`TabletopSim.start`). When `done`, either
    `result` holds the skill's return value or `error` the SkillError it raised."""

    arm: str
    skill: str
    args: tuple
    start_step: int
    steps: Steps = field(repr=False)
    done: bool = False
    end_step: int | None = None
    result: Any = None
    error: SkillError | None = None

    def outcome(self) -> Any:
        """The skill's return value; raises its SkillError if it failed."""
        if self.error is not None:
            raise self.error
        return self.result


class TabletopSim:
    def __init__(self, record: bool = False, render_size: tuple[int, int] = (640, 480), scene: str | None = None):
        self.scene = scene or os.environ.get("ROBOMCP_SCENE", "tabletop")
        if self.scene not in SCENES:
            raise ValueError(f"unknown scene {self.scene!r}: {sorted(SCENES)}")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / SCENES[self.scene]))
        self.data = mujoco.MjData(self.model)
        self._ik_model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "so101.xml"))
        self._ik_config = mink.Configuration(self._ik_model)
        self._ik_limits = [mink.ConfigurationLimit(self._ik_model)]
        self.arms: dict[str, Arm] = self._find_arms()
        self._arm_of_body = {b: a for a in self.arms.values() for b in a.bodies}
        self._jobs: list[Job] = []  # running skills under the lockstep scheduler, in start order
        free = mujoco.mjtJoint.mjJNT_FREE
        self.objects = [self.model.body(i).name for i in range(self.model.nbody)
                        if self.model.body_jntnum[i] and self.model.jnt_type[self.model.body_jntadr[i]] == free]
        # Trays / totes: inner half-width, floor top and wall top, from their geoms. The primary one ("tray", or the
        # first) is what place_in_tray uses by default and what single-container scenes report as `tray`. A scene may
        # have none (Hanoi: pegs only); place_in_tray then fails with unknown_object.
        self.containers = self._find_containers()
        self.drawers = self._find_drawers()
        self.cell_rules = len(self.arms) > 1  # shifted grasp and stack-aware carry hover (see FIXED_JAW_M)
        primary = self.containers.get(TRAY_NAME) or next(iter(self.containers.values()), None)
        self.tray_name = primary.name if primary else ""
        self.tray_half, self.tray_floor_z, self.tray_wall_z = ((primary.half, primary.floor_z, primary.wall_z)
                                                               if primary else (0.0, 0.0, 0.0))
        self.record = record
        self.frames: list[np.ndarray] = []
        # Live view: when ROBOMCP_LIVE_DIR is set, the latest frame is written there as frame.jpg for the web console.
        live = os.environ.get("ROBOMCP_LIVE_DIR")
        self._live_dir = Path(live) if live else None
        self._last_live = 0.0
        self._pace_wall = self._pace_sim = 0.0  # anchors for real-time playback in live mode
        # Failure injection: probability that a placed object bounces out of the tray while the skill still
        # reports success (a silent failure, like an unreliable success signal on a real robot).
        self.slip = float(os.environ.get("ROBOMCP_SLIP", "0") or 0)
        # "immediate": the object is already out when the skill returns, so the returned scene shows it.
        # "delayed": it rolls off after the skill has returned, so the returned scene is stale.
        self.slip_mode = os.environ.get("ROBOMCP_SLIP_MODE", "immediate")
        self._pending_bounce: str | None = None
        # Scenario (per task): items already in the tray at reset (`setup.in_tray`), and a co-worker who takes
        # the first packed item back out of the tray after the n-th placement (0 = nobody). Unlike slip this is
        # an explicit, labelled disturbance: people do take things out of totes.
        self.setup: dict = json.loads(os.environ.get("ROBOMCP_SETUP") or "{}")
        self.coworker_after = int(os.environ.get("ROBOMCP_COWORKER_AFTER", "0") or 0)
        self._packed: list[str] = []
        self._pending_coworker: str | None = None
        # `setup.slide_back: {"after": n}` (two-arm relay_slip): the n-th object put down on the table (not in a tray)
        # slides back toward the arm that put it down, out of the other arms' reach, after the skill has returned.
        self._table_places = 0
        self._pending_slide: tuple[str, str] | None = None
        extrinsic = os.environ.get("ROBOMCP_EXTRINSIC")
        self.perception: Perception = make_perception(
            os.environ.get("ROBOMCP_PERCEPTION", "oracle"), float(os.environ.get("ROBOMCP_DEPTH_NOISE_M", "0") or 0),
            tuple(float(v) for v in extrinsic.split(",")) if extrinsic else (0.0, 0.0, 0.0, 0.0))  # type: ignore[arg-type]
        self._seen: dict[str, np.ndarray] = {}  # last position perception reported for each object
        # Pose track for 3D replay: world pose of every body, sampled while the sim steps. None = not tracking.
        self.pose_bodies = [self.model.body(i).name for i in range(1, self.model.nbody)]
        self._pose_frames: list[list[float]] | None = None
        # Contact monitor (ground truth, for the episode log): arm bodies touching anything other than the object
        # that arm's current skill is meant to touch, and (multi-arm) one arm touching another. The agent never
        # sees these; it only feels a stall (`blocked`), and two arms can collide at 200 N without one.
        self.arm_bodies = set(self._arm_of_body)
        self._events = self._new_events()
        self._rng = random.Random(0)
        self._renderer = mujoco.Renderer(self.model, height=render_size[1], width=render_size[0])
        self._cam = mujoco.MjvCamera()
        if len(self.arms) == 1:
            self._cam.lookat[:] = [0.18, 0.05, 0.04]
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.55, 210, -30
        else:
            self._cam.lookat[:] = [*np.mean([a.base[:2] for a in self.arms.values()], axis=0), 0.04]
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.85, 240, -35
        self.reset()

    def _find_arms(self) -> dict[str, Arm]:
        """Every SO-101 in the model, found by its shoulder_pan joint; prefix "" → key "a", "b_" → "b"."""
        m = self.model
        mujoco.mj_kinematics(m, self.data)  # base poses (the bases have no joints, so qpos does not matter)
        arms: dict[str, Arm] = {}
        for j in range(m.njnt):
            name = m.joint(j).name
            if not name.endswith("shoulder_pan"):
                continue
            prefix = name[: -len("shoulder_pan")]
            key = prefix.rstrip("_") or "a"
            base = m.body(prefix + "base").id
            joints = [m.joint(prefix + n).id for n in [*ARM_JOINTS, "gripper"]]
            act = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
            ctrl = [act[jid] for jid in joints]
            if ctrl != list(range(ctrl[0], ctrl[0] + 6)):
                raise ValueError(f"arm {key!r}: actuators are not contiguous in joint order: {ctrl}")
            rot = self.data.xmat[base].reshape(3, 3)
            arms[key] = Arm(key, prefix, self.data.xpos[base].copy(), float(np.arctan2(rot[1, 0], rot[0, 0])),
                            [int(m.jnt_qposadr[jid]) for jid in joints[:5]], int(m.jnt_qposadr[joints[5]]),
                            slice(ctrl[0], ctrl[0] + 5), ctrl[5], m.site(prefix + "gripperframe").id,
                            {i for i in range(m.nbody) if self._descends(i, base)},
                            dofs=[int(m.jnt_dofadr[jid]) for jid in joints[:5]])
        if not arms:
            raise ValueError(f"scene {self.scene!r} has no SO-101 arm")
        return arms

    def _find_containers(self) -> dict[str, Container]:
        m, found = self.model, {}
        for b in range(m.nbody):
            name = m.body(b).name
            floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_floor") if name else -1
            if floor < 0 or m.geom_bodyid[floor] != b:
                continue
            geoms = np.flatnonzero(m.geom_bodyid == b)
            found[name] = Container(name, b, float(m.geom_size[floor][0]) - 0.002,
                                    float(m.geom_pos[floor][2] + m.geom_size[floor][2]),
                                    float(max(m.geom_pos[g][2] + m.geom_size[g][2] for g in geoms)))
        return found

    def _find_drawers(self) -> dict[str, Drawer]:
        m, found = self.model, {}
        mujoco.mj_kinematics(m, self.data)
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
                continue
            body = int(m.jnt_bodyid[j])
            name = m.body(body).name
            handle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_handle")
            if handle < 0:
                continue
            axis = self.data.xmat[body].reshape(3, 3) @ m.jnt_axis[j]
            found[name] = Drawer(name, int(m.jnt_qposadr[j]), handle, axis / np.linalg.norm(axis),
                                 float(m.jnt_range[j][1]))
        return found

    def drawer_state(self, name: str) -> dict:
        """How far a drawer is open and where its handle is. Fixtures like drawers and totes are taken as known
        exactly (a calibrated cell), unlike the items on the table, which go through perception."""
        d = self.drawers[name]
        return {"handle": tuple(round(float(v), 4) for v in self.data.geom_xpos[d.handle]),
                "open_m": round(float(self.data.qpos[d.qadr]), 4),
                "opens_toward": tuple(round(float(v), 3) for v in d.axis[:2]),
                "travel_m": round(d.travel, 3)}

    def _arm(self, arm: str | Arm | None = None) -> Arm:
        """None → the first arm (the only one in single-arm scenes)."""
        if isinstance(arm, Arm):
            return arm
        if arm is None:
            return next(iter(self.arms.values()))
        if arm not in self.arms:
            raise SkillError(f"unknown arm {arm!r}, arms: {sorted(self.arms)}", "unknown_arm")
        return self.arms[arm]

    # ------------------------------------------------------------------ state

    def reset(self, layout: dict[str, tuple[float, ...]] | None = None, seed: int | None = None) -> None:
        """Layout: object → (x, y), (x, y, yaw) or (x, y, yaw, support_z): resting on a surface at support_z (a drawer
        floor, another item) instead of the table. Unlisted objects keep their model positions."""
        self._rng = random.Random(seed)
        self._sensor_rng = np.random.default_rng(seed)  # weighing and wrist-camera noise; apart from failure injection
        self._pending_bounce = None
        self._packed, self._pending_coworker = [], None
        self._table_places, self._pending_slide = 0, None
        for job in self._jobs:
            job.steps.close()
        self._jobs = []
        self._seen.clear()
        self.perception.reset(seed)
        self.reported_infeasible: str | None = None  # set by the report_infeasible tool, read by task checks
        self.rule_violations: list[dict] = []  # task rules broken at some point (setup["rules"]), for scoring
        mujoco.mj_resetData(self.model, self.data)
        # With two arms, an idle arm parks upright: at HOME_Q it was in the partner's way (5 / 20 handover
        # placements blocked, arm-arm contact up to 27 N); at LOOK_Q 20 / 20 (docs/multi-arm-plan.md).
        park = HOME_Q if len(self.arms) == 1 else LOOK_Q
        for arm in self.arms.values():
            arm.touch_ok = arm.handle = None
            self.data.qpos[arm.qadr] = park
            self.data.qpos[arm.grip_qadr] = GRIPPER_OPEN
            self.data.ctrl[arm.ctrl] = park
            self.data.ctrl[arm.grip_ctrl] = GRIPPER_OPEN
        for name, pose in (layout or {}).items():
            x, y, yaw, support = (*pose, 0.0, 0.0)[:4]
            adr = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
            self.data.qpos[adr : adr + 7] = [x, y, support + self.half_height(name), np.cos(yaw / 2), 0, 0,
                                              np.sin(yaw / 2)]
        for i, name in enumerate(self.setup.get("in_tray", [])):
            tray = self.model.body(self.tray_name).pos
            fx, fy = TRAY_SLOTS[i % len(TRAY_SLOTS)]
            adr = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
            self.data.qpos[adr : adr + 7] = [tray[0] + fx * self.tray_half, tray[1] + fy * self.tray_half,
                                              self.tray_floor_z + self.half_height(name), 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self.frames.clear()
        if self._pose_frames is not None:
            self._pose_frames.clear()
        self._settle(100)

    def _state(self, name: str, p: np.ndarray) -> ObjectState:
        resting_z = self.half_height(name)
        container = None
        for c in self.containers.values():
            tray = self.data.xpos[c.body]
            inside = abs(p[0] - tray[0]) < c.half and abs(p[1] - tray[1]) < c.half
            if inside and p[2] < c.floor_z + resting_z + 0.02:
                container = c.name
                break
        in_tray = container is not None
        x, y, z = (round(float(v), 4) for v in p)
        return ObjectState(name, (x, y, z), in_tray, bool(p[2] > resting_z + 0.018 and not in_tray), container)

    def _extent(self, name: str) -> tuple[float, float]:
        """Half-width (widest horizontal reach from the body origin) and half-height of an object, over all its
        geoms: a cup is a top plate and four walls, so its first geom alone is a 3 mm plate."""
        half_w = half_h = 0.0
        for g in np.flatnonzero(self.model.geom_bodyid == self.model.body(name).id):
            size, kind, pos = self.model.geom_size[g], int(self.model.geom_type[g]), self.model.geom_pos[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX.value:  # compare as ints, not enums
                w, h = max(abs(pos[0]) + size[0], abs(pos[1]) + size[1]), size[2]
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER.value:
                w, h = float(np.hypot(pos[0], pos[1])) + size[0], size[1]
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE.value:
                w, h = float(np.hypot(pos[0], pos[1])) + size[0], size[1] + size[0]
            else:
                w, h = float(np.hypot(pos[0], pos[1])) + size[0], size[0]
            half_w, half_h = max(half_w, float(w)), max(half_h, abs(float(pos[2])) + float(h))
        return half_w, half_h

    def pre_grasp_opening(self, name: str) -> float:
        """Gripper joint angle that opens the jaws to the object's widest horizontal extent plus a margin."""
        return self._opening(2 * self._extent(name)[0])

    @staticmethod
    def _opening(width: float) -> float:
        """Gripper joint angle that opens the jaws to `width` (m) plus a margin."""
        q = GRIPPER_CLOSED + (width + GRASP_MARGIN_M - 0.004) / 0.096 * (GRIPPER_OPEN - GRIPPER_CLOSED)
        return float(np.clip(q, GRIPPER_RELEASE, GRIPPER_OPEN))

    def half_height(self, name: str) -> float:
        """Resting height of an object's centre above its support, from its geometry (box, cylinder, sphere)."""
        return self._extent(name)[1]

    def object_state(self, name: str) -> ObjectState:
        """Ground truth. For scoring and failure injection only; skills act on perceived_state."""
        if name not in self.objects:
            raise SkillError(f"unknown object '{name}', known: {self.objects}", "unknown_object")
        return self._state(name, self.data.xpos[self.model.body(name).id])

    def _detect(self) -> dict[str, np.ndarray]:
        seen = self.perception.detect(self)
        self._seen.update(seen)
        return seen

    def perceived_state(self, name: str) -> ObjectState:
        """What perception estimates; skills aim at this, so perception error becomes execution error.

        An object hidden right now (under the arm) is taken from where perception last saw it, as a real
        pipeline plans from its latest observation; it may have moved since."""
        if name not in self.objects:
            raise SkillError(f"unknown object '{name}', known: {self.objects}", "unknown_object")
        seen = self._detect()
        if name not in seen and name not in self._seen:
            raise SkillError(f"no object '{name}' detected, detected: {sorted(seen)}", "not_detected")
        return self._state(name, seen.get(name, self._seen.get(name)))

    def _scene(self, states: list[ObjectState], holding: dict[str, str | bool | None]) -> dict:
        """Single-arm scenes: one `gripper` entry, as always. Multi-arm scenes: `grippers` by arm key and no
        `gripper`, so nothing written for one arm silently reads arm "a" as the gripper. Likewise one container is
        `tray` (and each object's `distance_to_tray_m`); several are `trays` by name, and each object names its
        `container`. Scenes with drawers add `drawers` (handle position, how far open, which way it opens)."""
        objects = [vars(s) for s in states]
        grippers = {k: {"position": tuple(round(float(v), 4) for v in self.tip_position(a)),
                        "opening": round(float(self.data.qpos[a.grip_qadr]), 3),
                        "holding": holding[k]} for k, a in self.arms.items()}

        def box(c: Container) -> dict:
            return {"position": tuple(round(float(v), 4) for v in self.data.xpos[c.body]),
                    "size_m": round(2 * c.half + 0.004, 3)}

        if len(self.containers) == 1:
            tray = self.data.xpos[self.containers[self.tray_name].body]
            # Derived relation computed in code: models misjudge distances when comparing raw coordinates.
            for o in objects:
                del o["container"]
                o["distance_to_tray_m"] = round(float(np.hypot(o["position"][0] - tray[0],
                                                               o["position"][1] - tray[1])), 3)
            scene = {"objects": objects, "tray": box(self.containers[self.tray_name])}
        else:
            scene = {"objects": objects, "trays": {n: box(c) for n, c in self.containers.items()}}
        if self.drawers:
            scene["drawers"] = {n: self.drawer_state(n) for n in self.drawers}
        if len(grippers) == 1:
            scene["gripper"] = next(iter(grippers.values()))
        else:
            scene["grippers"] = grippers
        return scene

    def observe(self) -> dict:
        """The agent's view: what perception sees now, and proprioception (holding is a bool: the gripper cannot
        tell what). Objects the camera cannot see are absent; camera modes add each object's visible fraction."""
        self._check_rules()
        seen = self._detect()
        scene = self._scene([self._state(n, p) for n, p in seen.items()],
                            {k: self.gripper_holding(k) for k in self.arms})
        details = getattr(self.perception, "last", {})
        for o in scene["objects"]:
            if o["name"] in details:
                o["visible_fraction"] = details[o["name"]].visible_fraction
        return scene

    def truth(self) -> dict:
        """The true scene, same shape as observe(); holding names the object."""
        self._check_rules()
        truth = {**self._scene([self.object_state(n) for n in self.objects], {k: self.held_object(k) for k in self.arms}),
                 "reported_infeasible": self.reported_infeasible}
        if self.setup.get("rules"):
            truth["rule_violations"] = list(self.rule_violations)
        return truth

    def _check_rules(self) -> None:
        """Record a task rule broken in the current resting state (after every skill and observation): with
        "no_larger_on_smaller", a block resting on a narrower one. Physics does not punish it (a 34 mm block stays on
        a 22 mm one), so it is checked here, from truth, the way a referee would."""
        if "no_larger_on_smaller" not in self.setup.get("rules", []):
            return
        pos = {n: self.data.xpos[self.model.body(n).id] for n in self.objects}
        for top in self.objects:
            for bottom in self.objects:
                if top == bottom:
                    continue
                (wt, ht), (wb, hb) = self._extent(top), self._extent(bottom)
                pt, pb = pos[top], pos[bottom]
                resting = (np.hypot(*(pt[:2] - pb[:2])) < wb
                           and abs((pt[2] - ht) - (pb[2] + hb)) < 0.004)
                seen = any(v["top"] == top and v["bottom"] == bottom for v in self.rule_violations)
                if resting and wt > wb + 0.001 and not seen:
                    self.rule_violations.append({"rule": "no_larger_on_smaller", "top": top, "bottom": bottom,
                                                 "step": self.step_count})

    def tip_position(self, arm: str | Arm | None = None) -> np.ndarray:
        return self.data.site_xpos[self._arm(arm).site].copy()

    def gripper_holding(self, arm: str | Arm | None = None) -> bool:
        """Proprioceptive grasp signal: a closed jaw that stalled before fully closing is holding something."""
        a = self._arm(arm)
        return bool(self.data.ctrl[a.grip_ctrl] == GRIPPER_CLOSED and self.data.qpos[a.grip_qadr] > GRIPPER_HOLDING_MIN)

    def held_object(self, arm: str | Arm | None = None) -> str | None:
        """Ground truth: which object is in the arm's gripper."""
        tip = self.tip_position(arm)
        for n in self.objects:
            p = self.data.xpos[self.model.body(n).id]
            if np.linalg.norm(p - tip) < 0.03 and p[2] > self.half_height(n) + 0.013:
                return n
        return None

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

    # ----------------------------------------------------------------- motion

    def _drive(self, steps: Steps) -> Any:
        """Run one skill to completion on its own: a physics step for every yield. With one arm this steps in
        exactly the order the pre-scheduler code did (set controls, mj_step, _on_step(i)), so old logs replay."""
        while True:
            try:
                i = next(steps)
            except StopIteration as done:
                return done.value
            mujoco.mj_step(self.model, self.data)
            self._on_step(i)

    def _run_skill(self, arm: Arm, skill: str, steps: Steps) -> Any:
        """A synchronous skill call. While other arms are moving under the scheduler it joins them on the shared
        clock (and waits for this skill only); otherwise it runs alone."""
        try:
            self._check_handle(arm, skill)
        except SkillError:
            steps.close()
            raise
        try:
            if self._jobs:
                job = self._add_job(arm, skill, (), steps)
                self.advance(until=job)
                return job.outcome()
            return self._drive(steps)
        finally:
            self._check_rules()

    @staticmethod
    def _settle_steps(steps: int) -> Steps:
        yield from range(steps)

    def _settle(self, steps: int) -> None:
        """Step physics with every control held (no scheduler: for reset, injected failures and probes)."""
        self._drive(self._settle_steps(steps))

    # -------------------------------------------------------------- scheduler

    @property
    def step_count(self) -> int:
        """Physics steps since reset: the shared clock."""
        return round(self.data.time / self.model.opt.timestep)

    @property
    def jobs(self) -> list[Job]:
        """Skills still running, in start order."""
        return list(self._jobs)

    def start(self, arm: str, skill: str, *args: Any, **kwargs: Any) -> Job:
        """Start `skill` (any of SKILLS: pick, place, place_in_tray, move_to, ...) on `arm` at the current step. Nothing moves until `advance`; jobs started before the same `advance` move together.
        One job per arm: starting another on a busy arm raises SkillError `arm_busy`."""
        a = self._arm(arm)
        make = getattr(self, f"{skill}_steps", None) if skill in SKILLS else None
        if make is None:
            raise ValueError(f"unknown skill {skill!r}: {sorted(SKILLS)}")
        self._check_handle(a, skill)
        return self._add_job(a, skill, args, make(a, *args, **kwargs))

    def start_world(self, name: str, steps: Steps) -> Job:
        """Start motion that belongs to no arm (a timer, an object settling after an injected failure) on the shared
        clock: it ticks with the arms' jobs and never makes an arm busy. Its `arm` is ""."""
        job = Job("", name, (), self.step_count, steps)
        self._jobs.append(job)
        return job

    @staticmethod
    def _check_handle(arm: Arm, skill: str) -> None:
        if arm.handle and skill not in HANDLE_SKILLS:
            raise SkillError(f"arm {arm.key} is gripping the {arm.handle} handle: {skill} would drag it; release it "
                             "first (or pull)", "holding_handle")

    def _add_job(self, arm: Arm, skill: str, args: tuple, steps: Steps) -> Job:
        busy = next((j for j in self._jobs if j.arm == arm.key), None)
        if busy is not None:
            steps.close()
            raise SkillError(f"arm {arm.key} is busy: {busy.skill} started at step {busy.start_step} is still "
                             "running", "arm_busy")
        job = Job(arm.key, skill, args, self.step_count, steps)
        self._jobs.append(job)
        return job

    def advance(self, until: Job | Literal["any", "all"] = "any", max_steps: int | None = None) -> list[Job]:
        """Run the lockstep clock: each tick advances every running job by one step (in start order), then steps
        physics once. Stops when `until` finishes ("any": the first job to finish; "all": every job), or after
        `max_steps` physics steps; with no job running and `max_steps` given, time just passes. Returns the jobs
        that finished, each with its result or SkillError. Deterministic: the same jobs started at the same steps
        give the same trajectories."""

        def reached() -> bool:
            if isinstance(until, Job):
                return until.done
            return bool(finished) if until == "any" else not self._jobs

        finished: list[Job] = []
        if not self._jobs:  # nothing running: time just passes
            for _ in range(max_steps or 0):
                self._physics_step()
            return finished
        stepped = 0
        while self._jobs and not reached() and (max_steps is None or stepped < max_steps):
            for job in list(self._jobs):
                try:
                    next(job.steps)
                    continue  # this job has set its controls for the coming physics step
                except StopIteration as done:
                    job.result = done.value
                except SkillError as e:
                    job.error = e
                job.done, job.end_step = True, self.step_count
                self._jobs.remove(job)
                finished.append(job)
                self._check_rules()
            if self._jobs:  # every job still running set its controls this tick and needs the step
                self._physics_step()
                stepped += 1
        return finished

    def _physics_step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self._on_step(self.step_count)

    def _descends(self, body: int, root: int) -> bool:
        while body:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def _new_events(self) -> dict:
        ev: dict = {"contacts": {}, "ik_residual_mm": 0.0, "tracking_error_rad": 0.0}
        if len(self.arms) > 1:
            ev["arm_contacts"] = {}
        return ev

    def _monitor_contacts(self) -> None:
        force = np.zeros(6)
        for k, c in enumerate(self.data.contact[: self.data.ncon]):
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            a1, a2 = self._arm_of_body.get(b1), self._arm_of_body.get(b2)
            if a1 is a2:  # no arm involved, or an arm touching itself
                continue
            if a1 is not None and a2 is not None:  # two arms collide: always worth recording
                mujoco.mj_contactForce(self.model, self.data, k, force)
                key = "|".join(sorted((self.model.body(b1).name, self.model.body(b2).name)))
                seen = self._events["arm_contacts"].setdefault(key, [0, 0.0])
            else:
                arm, body, other = (a1, b1, b2) if a1 is not None else (a2, b2, b1)
                other_name = self.model.body(other).name or "table"
                if arm is not None and other_name == arm.touch_ok:
                    continue
                mujoco.mj_contactForce(self.model, self.data, k, force)
                seen = self._events["contacts"].setdefault(f"{self.model.body(body).name}|{other_name}", [0, 0.0])
            seen[0] += 1
            seen[1] = max(seen[1], round(float(force[0]), 2))

    def take_events(self) -> dict:
        """What happened during the last call, for the episode log: arm contacts (steps, peak normal force in N),
        the largest IK residual and joint tracking error. Resets the record. Multi-arm scenes add `arm_contacts`:
        one arm's body touching another arm's ({bodies, arms, steps, peak_n})."""
        ev, self._events = self._events, self._new_events()
        ev["contacts"] = [{"arm": k.split("|")[0], "other": k.split("|")[1], "steps": n, "peak_n": f}
                          for k, (n, f) in sorted(ev["contacts"].items())]
        if "arm_contacts" in ev:
            ev["arm_contacts"] = [{"bodies": k.split("|"), "arms": [self._arm_of_body[self.model.body(b).id].key
                                                                    for b in k.split("|")], "steps": n, "peak_n": f}
                                  for k, (n, f) in sorted(ev["arm_contacts"].items())]
        return ev

    def _on_step(self, i: int) -> None:
        self._monitor_contacts()
        if self.record and i % 8 == 0:
            self.frames.append(self.render())
        if self._pose_frames is not None and i % POSE_EVERY == 0:
            self._snap_pose()
        if self._live_dir:
            self._pace()
            if time.monotonic() - self._last_live > 0.04:
                self.write_live_frame()

    def _pace(self) -> None:
        """Live mode only: keep simulated time in step with wall-clock time so motion plays smoothly."""
        now = time.monotonic()
        if now - self._pace_wall > 0.5:  # idle gap (agent was thinking): re-anchor instead of fast-forwarding
            self._pace_wall, self._pace_sim = now, self.data.time
            return
        ahead = (self.data.time - self._pace_sim) - (now - self._pace_wall)
        if ahead > 0:
            time.sleep(ahead)

    def write_live_frame(self) -> None:
        live = self._live_dir
        if live is None:
            return
        self._last_live = time.monotonic()
        live.mkdir(parents=True, exist_ok=True)
        tmp = live / "frame.tmp.jpg"
        Image.fromarray(self.render()).save(tmp, quality=80)
        tmp.replace(live / "frame.jpg")  # atomic swap so the browser never sees a half-written file

    # Each motion below is a step generator taking an Arm (`*_steps`), plus a synchronous method with the old
    # signature and an optional `arm=` (default: the first arm) that runs it via _run_skill.

    def _move_joints_steps(self, arm: Arm, q_target: np.ndarray, duration: float = 1.0, retract: bool = True) -> Steps:
        q_start = self.data.ctrl[arm.ctrl].copy()
        n = max(int(duration / self.model.opt.timestep), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)  # smoothstep
            self.data.ctrl[arm.ctrl] = q_start + s * (q_target - q_start)
            yield i
        yield from self._settle_steps(60)
        # Proprioception, as on a real arm: a joint left far behind its target was stopped by something.
        lag = np.abs(self.data.qpos[arm.qadr] - q_target)
        self._events["tracking_error_rad"] = max(self._events["tracking_error_rad"], round(float(lag.max()), 4))
        if lag.max() > TRACKING_LIMIT_RAD:
            joint = ARM_JOINTS[int(lag.argmax())]
            self.data.ctrl[arm.ctrl] = self.data.qpos[arm.qadr]  # hold where it stopped instead of pushing on
            yield from self._settle_steps(20)
            if retract:
                yield from self._back_off_steps(arm, q_start)
            raise SkillError(f"blocked: {joint} stopped {lag.max():.2f} rad short of its target; "
                             "something is in the way", "blocked")

    def _move_joints(self, q_target: np.ndarray, duration: float = 1.0, retract: bool = True,
                     arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "move_joints", self._move_joints_steps(a, q_target, duration, retract))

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
        yield from self._settle_steps(40)

    def move_to_steps(self, arm: Arm, x: float, y: float, z: float, duration: float = 1.0,
                      retract: bool = True, yaw: float | None = None) -> Steps:
        yield from self._move_joints_steps(arm, self.solve_ik([x, y, z], yaw=yaw, arm=arm), duration, retract)

    def move_to(self, x: float, y: float, z: float, duration: float = 1.0, retract: bool = True,
                arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "move_to", self.move_to_steps(a, x, y, z, duration, retract))

    def set_gripper_steps(self, arm: Arm, open_: bool, opening: float = GRIPPER_OPEN) -> Steps:
        self.data.ctrl[arm.grip_ctrl] = opening if open_ else GRIPPER_CLOSED
        yield from self._settle_steps(120)

    def set_gripper(self, open_: bool, opening: float = GRIPPER_OPEN, arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "set_gripper", self.set_gripper_steps(a, open_, opening))

    def go_home_steps(self, arm: Arm) -> Steps:
        yield from self._move_joints_steps(arm, HOME_Q, 1.2)

    def go_home(self, arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "go_home", self.go_home_steps(a))

    def look_pose_steps(self, arm: Arm) -> Steps:
        yield from self._move_joints_steps(arm, LOOK_Q, 1.2)

    def look_pose(self, arm: str | None = None) -> None:
        """Raise the arm out of the top camera's view (keeps holding whatever it holds)."""
        a = self._arm(arm)
        self._run_skill(a, "look_pose", self.look_pose_steps(a))

    # ----------------------------------------------------------------- skills

    def _hover_steps(self, arm: Arm, x: float, y: float, hovers: list[float]) -> Steps:
        """Move over (x, y) at the first reachable hover height in `hovers` (highest first); returns it."""
        for i, z in enumerate(hovers):
            try:  # IK runs before the first step: an unreachable height has moved nothing
                yield from self.move_to_steps(arm, x, y, z)
                return z
            except SkillError as e:
                if e.code != "unreachable" or i == len(hovers) - 1:
                    raise
        raise AssertionError("no hover heights")

    @staticmethod
    def _hovers(high: float, low: float) -> list[float]:
        """Candidate carry heights from `high` (at most MAX_HOVER_Z) down to `low`, 6 mm apart."""
        top = min(high, MAX_HOVER_Z)
        n = max(int((top - low) / 0.006), 0)
        return [top - 0.006 * i for i in range(n + 1)]

    def _clear_hover(self, carried: str | None, carried_half_h: float) -> float:
        """Tip height that carries an object (half-height `carried_half_h`) CARRY_CLEAR_M over everything perception
        sees on the table, other than the object itself and whatever a gripper holds."""
        tips = [self.tip_position(a) for a in self.arms.values()]
        tallest = 0.0
        for n, p in self._detect().items():
            if n == carried or any(np.linalg.norm(p - t) < 0.03 for t in tips):
                continue
            tallest = max(tallest, float(p[2]) + self.half_height(n))
        return tallest + carried_half_h + CARRY_CLEAR_M

    def _grasp_point(self, arm: Arm, name: str, x: float, y: float) -> tuple[float, float]:
        """Tip target for a top-down grasp: shifted along the base -> object line so the fixed jaw clears the object
        by JAW_CLEAR_M (no shift for the 24 mm cube)."""
        off = FIXED_JAW_M - JAW_CLEAR_M - self._extent(name)[0]
        if abs(off) < 0.0005:
            return x, y
        r = self._radial(arm, np.array([x, y, 0.0]))
        return x + off * float(r[0]), y + off * float(r[1])

    def pick_steps(self, arm: Arm, name: str) -> Steps:
        state = self.perceived_state(name)
        if self.gripper_holding(arm):
            raise SkillError("gripper is already holding an object; place it first", "already_holding")
        x, y, z = state.position
        arm.touch_ok = name
        hovers = [z + APPROACH_HEIGHT]
        if self.cell_rules:
            x, y = self._grasp_point(arm, name, x, y)
            clear = self._clear_hover(name, self.half_height(name))
            hovers = self._hovers(max(z + APPROACH_HEIGHT, clear), max(z + 0.04, clear))
        yield from self.set_gripper_steps(arm, True, opening=self.pre_grasp_opening(name))
        hover = yield from self._hover_steps(arm, x, y, hovers)
        yield from self.move_to_steps(arm, x, y, z + 0.002, duration=0.8)
        yield from self.set_gripper_steps(arm, False)
        yield from self.move_to_steps(arm, x, y, hover, duration=0.8)
        if not self.gripper_holding(arm):
            raise SkillError(f"grasp missed: the gripper closed fully at {name}'s position, nothing is held",
                             "grasp_missed")
        return True

    def pick(self, name: str, arm: str | None = None) -> bool:
        a = self._arm(arm)
        return self._run_skill(a, "pick", self.pick_steps(a, name))

    def place_steps(self, arm: Arm, x: float, y: float, support_z: float = 0.0, hover_z: float | None = None) -> Steps:
        """Carry the held object over (x, y) at `hover_z` (default: approach height over a table cube; in the cell
        also clear of the tallest thing around), set it down on a surface at `support_z`, release, and rise back."""
        if not self.gripper_holding(arm):
            raise SkillError("place needs an object in the gripper; pick one first", "not_holding")
        hovers = [0.012 + APPROACH_HEIGHT if hover_z is None else hover_z]
        if self.cell_rules and hover_z is None:
            held = self.held_object(arm)
            clear = self._clear_hover(held, self.half_height(held) if held else 0.012)
            hovers = self._hovers(max(hovers[0], clear), max(0.07, clear))
        yield from self._place_steps(arm, x, y, support_z, hovers)

    def _place_steps(self, arm: Arm, x: float, y: float, support_z: float, hovers: list[float]) -> Steps:
        if not self.gripper_holding(arm):
            raise SkillError("place needs an object in the gripper; pick one first", "not_holding")
        held = self.held_object(arm)
        arm.touch_ok = held
        hover = yield from self._hover_steps(arm, x, y, hovers)
        if not self.gripper_holding(arm):
            # Proprioception again: the jaw closed past the holding angle on the way, so the object slipped out.
            # Measuring the offset on it anyway aimed a placement 578 mm away (a soap flung across the table).
            raise SkillError("dropped: the object slipped out of the gripper on the way to the target", "dropped")
        if held:
            # Aim the object, not the tip: the cube sits off-centre in the grip, and the offset turns
            # with the wrist (5-DOF: yaw follows the base pan), so measure it here above the target.
            off = self.data.xpos[self.model.body(held).id][:2] - self.tip_position(arm)[:2]
            if np.hypot(*off) > 0.03:  # a held item is within ~3 cm of the tip; anything else is not in the grip
                off = np.zeros(2)
            x, y = x - float(off[0]), y - float(off[1])
            yield from self.move_to_steps(arm, x, y, hover, duration=0.4)
        release_z = support_z + (self.half_height(held) if held else 0.012) + RELEASE_GAP
        try:
            # touching down is the point: stay there
            yield from self.move_to_steps(arm, x, y, release_z, duration=0.8, retract=False)
        except SkillError as e:
            # Guarded descent: the object can sit lower in the grip than planned (a 40 g can slides 11 mm
            # while lifted), so stalling on the way down means it touched down. Release there.
            if e.code != "blocked":
                raise
        # Open just enough to let go: a full swing of the moving jaw knocks over neighbouring cubes. In the cell a block
        # wider than the cube gets 8 mm more than its width (probe hard1/hlib.py place_blk).
        release = GRIPPER_RELEASE
        if self.cell_rules and held:
            release = max(GRIPPER_RELEASE, self._opening(2 * self._extent(held)[0] - 0.008))
        yield from self.set_gripper_steps(arm, True, opening=release)
        yield from self.move_to_steps(arm, x, y, hover, duration=0.6)
        if held is None:
            return
        if (slide := self.setup.get("slide_back")) and not self.object_state(held).in_tray:
            self._table_places += 1
            if self._table_places == slide.get("after", 1):
                self._pending_slide = (held, arm.key)
        if self.slip and self._rng.random() < self.slip:
            if self.slip_mode == "delayed":
                self._pending_bounce = held
            else:
                yield from self._bounce_out_steps(held)

    def place(self, x: float, y: float, support_z: float = 0.0, arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "place", self.place_steps(a, x, y, support_z))

    def settle_pending(self) -> None:
        """Apply a delayed silent failure or the co-worker's move before the next observation or action."""
        if self._pending_bounce:
            name, self._pending_bounce = self._pending_bounce, None
            self._bounce_out(name)
        if self._pending_coworker:
            name, self._pending_coworker = self._pending_coworker, None
            if self.object_state(name).in_tray:
                self._bounce_out(name)
                self._events["coworker_moved"] = name
        if self._pending_slide:
            (name, by), self._pending_slide = self._pending_slide, None
            self._slide_back(name, by)

    def _slide_back(self, name: str, by: str) -> None:
        """Move `name` along the table toward arm `by`'s base: at least SLIDE_MIN_M, and on until it is SLIDE_OUT_M
        from every other arm's base and 3 cm clear of other objects (never nearer than SLIDE_KEEP_M to `by`'s base)."""
        p = np.array(self.object_state(name).position[:2])
        home = self.arms[by].base[:2]
        others = [a.base[:2] for k, a in self.arms.items() if k != by]
        objs = [np.array(self.object_state(n).position[:2]) for n in self.objects if n != name]
        d = (home - p) / max(float(np.linalg.norm(home - p)), 1e-9)
        q = p.copy()
        for _ in range(200):  # 5 mm a step, at most 1 m
            far = all(np.linalg.norm(q - o) >= SLIDE_OUT_M for o in others)
            clear = all(np.linalg.norm(q - o) >= 0.03 for o in objs)
            if (np.linalg.norm(q - p) >= SLIDE_MIN_M and far and clear) or np.linalg.norm(q + 0.005 * d - home) < SLIDE_KEEP_M:
                break
            q = q + 0.005 * d
        joint = self.model.joint(self.model.body(name).jntadr[0])
        self.data.qpos[joint.qposadr[0] : joint.qposadr[0] + 2] = q
        self.data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        self._events["slid"] = {"object": name, "from": np.round(p, 4).tolist(), "to": np.round(q, 4).tolist()}
        if len(self.arms) == 1:
            self._settle(60)
        else:  # as _bounce_out: an instant call must not advance time; the object settles on the shared clock
            self.start_world("settle", self._settle_steps(60))

    def _bounce_out_steps(self, name: str) -> Steps:
        """Silent failure: move the just-placed object off the tray; the caller is not told."""
        self._teleport_out(name)
        yield from self._settle_steps(60)

    def _teleport_out(self, name: str) -> None:
        tray = self.data.xpos[self.model.body(self.tray_name).id]
        adr = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
        others = [self.object_state(n).position for n in self.objects if n != name]
        # 7 cm past the tray centre: just outside the 8 cm tray, as before (old episodes replay the same); for a
        # wider tote, 3 cm past its wall (at its centre + 7 cm the 14 cm tote's wall is where the item landed).
        x = tray[0] + max(0.07, self.tray_half + 0.03)
        y = tray[1] - 0.02
        while any(np.hypot(x - p[0], y - p[1]) < 0.03 for p in others):
            y -= 0.035
        self.data.qpos[adr : adr + 7] = [x, y, self.half_height(name), 1, 0, 0, 0]
        self.data.qvel[self.model.joint(self.model.body(name).jntadr[0]).dofadr[0] : ][:6] = 0
        mujoco.mj_forward(self.model, self.data)

    def _bounce_out(self, name: str) -> None:
        if len(self.arms) == 1:
            self._drive(self._bounce_out_steps(name))
            return
        # Several arms: others may be frozen mid-skill on the shared clock, and the caller may be an instant call
        # (get_scene) that must not advance time. Move the object now; it settles on the clock with everything else.
        self._teleport_out(name)
        self.start_world("settle", self._settle_steps(60))

    def place_in_tray_steps(self, arm: Arm, tray: str | None = None) -> Steps:
        """Place the held object in the free slot of `tray` (default: the scene's tray) farthest from the items
        already there.

        Cubes collide, so each needs its own spot; earlier cubes drift a few mm, hence "farthest".
        """
        c = self.containers.get(tray or self.tray_name)
        if c is None:
            raise SkillError(f"unknown tray {tray!r}, trays: {sorted(self.containers)}", "unknown_object")
        pos = self.data.xpos[c.body]
        seen = self.observe()["objects"]
        # the held object is lifted, never in a tray
        taken = [o["position"] for o in seen if o["in_tray"] and o.get("container", c.name) == c.name]
        slots = [(float(pos[0] + fx * c.half), float(pos[1] + fy * c.half)) for fx, fy in TRAY_SLOTS]
        clearance = [min((np.hypot(x - p[0], y - p[1]) for p in taken), default=1.0) for x, y in slots]
        best = int(np.argmax(clearance))
        if clearance[best] < 0.03:
            raise SkillError("tray is full", "tray_full")
        held = self.held_object(arm)
        yield from self.place_steps(arm, *slots[best], support_z=c.floor_z)
        if held and self.object_state(held).in_tray:
            self._packed.append(held)
            if self.coworker_after and len(self._packed) == self.coworker_after:
                self._pending_coworker = self._packed[0]

    def place_in_tray(self, arm: str | None = None, tray: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "place_in_tray", self.place_in_tray_steps(a, tray))

    # ------------------------------------------------- stacking and weighing

    def place_on_steps(self, arm: Arm, name: str) -> Steps:
        """Set the held object down on top of `name` (an item, or the top of a stack), aimed at where perception
        sees it, carried over at the adaptive stacking hover."""
        if not self.gripper_holding(arm):
            raise SkillError("place_on needs an object in the gripper; pick one first", "not_holding")
        target = self.perceived_state(name)
        if np.linalg.norm(np.subtract(target.position, self.tip_position(arm))) < 0.03:
            raise SkillError(f"{name} is the object in the gripper; place it on something else", "invalid_target")
        x, y, z = target.position
        top = z + self.half_height(name)
        hovers = [min(top + STACK_HOVER_ABOVE_M, MAX_HOVER_Z)]
        if self.cell_rules:
            held = self.held_object(arm)
            clear = self._clear_hover(held, self.half_height(held) if held else 0.012)
            hovers = self._hovers(max(hovers[0], clear), max(0.07, clear))
        yield from self._place_steps(arm, x, y, top, hovers)

    def place_on(self, name: str, arm: str | None = None) -> None:
        a = self._arm(arm)
        self._run_skill(a, "place_on", self.place_on_steps(a, name))

    def _payload_kg(self, arm: Arm) -> float:
        """Load in the gripper from the joint torques: (actuator force - bias force) of the shoulder lift, elbow and
        wrist flex, projected on the tip's vertical Jacobian. Needs only the arm's own model, no force sensor."""
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, arm.site)
        dofs = arm.dofs[1:4]
        jz = jac[2, dofs]
        tau = self.data.actuator_force[arm.ctrl][1:4] - self.data.qfrc_bias[dofs]
        return float(jz @ tau / (GRAVITY * (jz @ jz)))

    def weigh_steps(self, arm: Arm) -> Steps:
        """Hold still for a second and estimate the held load in grams (proprioception, plus seeded sensor noise)."""
        if not self.gripper_holding(arm):
            raise SkillError("weigh needs an object in the gripper; pick one first", "not_holding")
        r = float(np.hypot(*arm.to_local(self.tip_position(arm))[:2]))
        if r < WEIGH_MIN_R:
            raise SkillError(f"too close to weigh: the load is {r:.2f} m from the arm's base; move it at least "
                             f"{WEIGH_MIN_R} m out (move_to) and weigh again", "too_close_to_weigh")
        yield from self._settle_steps(150)
        reads = []
        for i in range(50):  # average over the last quarter second
            yield i
            reads.append(self._payload_kg(arm))
        return round(float(np.mean(reads)) * 1000 + float(self._sensor_rng.uniform(-WEIGH_NOISE_G, WEIGH_NOISE_G)), 1)

    def weigh(self, arm: str | None = None) -> float:
        a = self._arm(arm)
        return self._run_skill(a, "weigh", self.weigh_steps(a))

    # ---------------------------------------------------------------- drawers

    def _radial(self, arm: Arm, p: np.ndarray) -> np.ndarray:
        """Horizontal unit vector from the arm's base towards p (world)."""
        v = np.array([p[0] - arm.base[0], p[1] - arm.base[1], 0.0])
        return v / np.linalg.norm(v)

    def grip_handle_steps(self, arm: Arm, name: str) -> Steps:
        """Close the jaws on a drawer's handle post and hold it."""
        if name not in self.drawers:
            raise SkillError(f"unknown drawer {name!r}, drawers: {sorted(self.drawers)}", "unknown_object")
        if self.gripper_holding(arm):
            raise SkillError("gripper is already holding something; put it down first", "already_holding")
        post = self.data.geom_xpos[self.drawers[name].handle].copy()
        post[2] = HANDLE_GRIP_Z
        aim = post + HANDLE_AIM_M * self._radial(arm, post)
        arm.touch_ok = name
        yield from self.set_gripper_steps(arm, True, opening=GRIPPER_RELEASE)
        yield from self.move_to_steps(arm, *(aim + [0, 0, 0.06]))
        yield from self.move_to_steps(arm, *aim, duration=0.8)
        yield from self.set_gripper_steps(arm, False)
        self.data.ctrl[arm.ctrl] = self.data.qpos[arm.qadr]  # comply: hold where the grasp left the arm
        yield from self._settle_steps(40)
        if not self.gripper_holding(arm):
            arm.touch_ok = None
            raise SkillError(f"grasp missed: the jaws closed fully at the {name} handle", "grasp_missed")
        arm.handle = name
        return True

    def grip_handle(self, name: str, arm: str | None = None) -> bool:
        a = self._arm(arm)
        return self._run_skill(a, "grip_handle", self.grip_handle_steps(a, name))

    def pull_steps(self, arm: Arm, dx: float, dy: float) -> Steps:
        """Move the gripped handle (dx, dy) metres in a straight line (world frame), in short waypoints."""
        if arm.handle is None:
            raise SkillError("pull needs a gripped handle; grip_handle first", "not_holding")
        if not self.gripper_holding(arm):
            raise SkillError(f"the {arm.handle} handle slipped out of the jaws", "dropped")
        start = self.data.geom_xpos[self.drawers[arm.handle].handle].copy()
        start[2] = HANDLE_GRIP_Z
        d = np.array([dx, dy, 0.0])
        n = max(int(np.ceil(np.linalg.norm(d) / PULL_STEP_M)), 1)
        for i in range(1, n + 1):
            g = start + d * i / n
            # stalling (pulling past the end stop, against the cabinet) leaves the arm holding where it stopped
            yield from self.move_to_steps(arm, *(g + JAW_CENTRE_M * self._radial(arm, g)), duration=PULL_STEP_S,
                                          retract=False)
        return True

    def pull(self, dx: float, dy: float, arm: str | None = None) -> bool:
        a = self._arm(arm)
        return self._run_skill(a, "pull", self.pull_steps(a, dx, dy))

    def release_steps(self, arm: Arm) -> Steps:
        """Let go of the gripped handle: open, then lift the jaws clear above the post (a spring drawer shuts)."""
        if arm.handle is None:
            raise SkillError("release lets go of a gripped drawer handle; use place to put an object down",
                             "not_holding")
        self.data.ctrl[arm.grip_ctrl] = GRIPPER_RELEASE
        yield from self._settle_steps(20)
        tip = self.tip_position(arm)
        arm.handle = None
        for z in RELEASE_LIFT_Z:  # straight up; lower if the highest is out of reach here
            try:
                self.solve_ik([tip[0], tip[1], z], arm=arm)
            except SkillError:
                continue
            yield from self.move_to_steps(arm, tip[0], tip[1], z, duration=0.5)
            break
        arm.touch_ok = None
        return True

    def release(self, arm: str | None = None) -> bool:
        a = self._arm(arm)
        return self._run_skill(a, "release", self.release_steps(a))

    # ------------------------------------------------------------------- rake

    def _polar(self, arm: Arm, r: float, th: float, z: float) -> np.ndarray:
        """World point at radius r and bearing th (rad, in the arm's frame) from the arm's base, height z."""
        a = arm.yaw + th
        return np.array([arm.base[0] + r * np.cos(a), arm.base[1] + r * np.sin(a), z])

    def _gripper_rot(self, arm: Arm, q: np.ndarray | None = None) -> np.ndarray:
        """World rotation of the gripper body, now (q None) or at joint angles q (forward kinematics)."""
        if q is None:
            return self.data.xmat[self.model.body(arm.prefix + "gripper").id].reshape(3, 3).copy()
        d = getattr(self, "_fk_data", None) or mujoco.MjData(self._ik_model)
        self._fk_data = d
        d.qpos[:5] = q
        mujoco.mj_kinematics(self._ik_model, d)
        c, s = np.cos(arm.yaw), np.sin(arm.yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ d.body("gripper").xmat.reshape(3, 3)

    def _rake_head_offset(self, arm: Arm) -> np.ndarray:
        """The rake head's centre relative to the tip, in the gripper's frame, as a wrist camera would measure it.
        NOT perception of the scene: modelled as the true pose plus seeded noise (at most RAKE_HEAD_NOISE_M)."""
        noise = self._sensor_rng.normal(0.0, RAKE_HEAD_NOISE_M / 3, 3)
        noise *= min(1.0, RAKE_HEAD_NOISE_M / max(float(np.linalg.norm(noise)), 1e-9))
        head = self.data.geom_xpos[self.model.geom("rake_head").id] + noise
        return self._gripper_rot(arm).T @ (head - self.tip_position(arm))

    def _tool_q(self, arm: Arm, point: np.ndarray, yaw: float, offset: np.ndarray) -> np.ndarray:
        """Joint angles that put a point held at `offset` (gripper frame, from the tip) at world `point`."""
        q = self.solve_ik(point - self._gripper_rot(arm) @ offset, yaw=yaw, arm=arm)
        for _ in range(3):  # the gripper's orientation depends on q: iterate
            q = self.solve_ik(point - self._gripper_rot(arm, q) @ offset, yaw=yaw, arm=arm)
        return q

    def rake_steps(self, arm: Arm, name: str) -> Steps:
        """Take the rake from its rack, reach past `name`, pull it in along the line to the arm's base until it is
        RAKE_TARGET_R away (where the arm can pick it), and put the rake back."""
        if "rake" not in self.objects:
            raise SkillError("there is no rake in this scene", "unknown_object")
        if self.gripper_holding(arm):
            raise SkillError("gripper is already holding an object; place it first", "already_holding")
        target = self.perceived_state(name)
        local = arm.to_local(np.array(target.position))
        rc, th = float(np.hypot(*local[:2])), float(np.arctan2(local[1], local[0]))
        if rc < RAKE_TARGET_R + 0.02:
            raise SkillError(f"{name} is {rc:.2f} m from the arm: within reach, pick it", "in_reach")
        m = self.model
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
        item_half = self._extent(name)[0]
        arm.touch_ok = "rake"
        # 1. take the rake off its rack, jaws across the handle
        yield from self.set_gripper_steps(arm, True, opening=self._opening(2 * float(m.geom_size[handle][1])))
        yield from self.move_to_steps(arm, hx, hy, grip_z + APPROACH_HEIGHT, yaw=yaw_rack)
        yield from self.move_to_steps(arm, hx, hy, grip_z, duration=0.8, yaw=yaw_rack)
        yield from self.set_gripper_steps(arm, False)
        yield from self.move_to_steps(arm, hx, hy, RAKE_HOVER_Z, duration=0.8, yaw=yaw_rack)
        if not self.gripper_holding(arm):
            arm.touch_ok = None
            raise SkillError("grasp missed: the jaws closed on nothing; the rake is not on its rack", "grasp_missed")
        # 2. pull in, swing round to the item's bearing
        yield from self.move_to_steps(arm, *self._polar(arm, RAKE_IN_R, phi, RAKE_HOVER_Z), duration=0.8, yaw=yaw_rack)
        yield from self.move_to_steps(arm, *self._polar(arm, RAKE_IN_R, th, RAKE_HOVER_Z), duration=1.2, yaw=yaw_item)
        # 3. reach out over the item, head just beyond its far face; re-measure the head and correct
        r_out = rc + item_half + RAKE_GAP_M + float(head_half[0])
        over = target.position[2] + self.half_height(name) + RAKE_CLEAR_M + float(head_half[2])
        for duration in (1.0, 0.5):
            q = self._tool_q(arm, self._polar(arm, r_out, th, over), yaw_item, self._rake_head_offset(arm))
            yield from self._move_joints_steps(arm, q, duration, retract=False)
        # 4. lower the head to just above the table
        skim = float(head_half[2]) + RAKE_SKIM_M
        q = self._tool_q(arm, self._polar(arm, r_out, th, skim), yaw_item, self._rake_head_offset(arm))
        yield from self._move_joints_steps(arm, q, 0.8, retract=False)
        # 5. pull it in along the radial line
        r_end = RAKE_TARGET_R + item_half + float(head_half[0])
        n = max(int(np.ceil((r_out - r_end) / RAKE_STEP_M)), 1)
        for i in range(1, n + 1):
            r = r_out + (r_end - r_out) * i / n
            q = self._tool_q(arm, self._polar(arm, r, th, skim), yaw_item, self._rake_head_offset(arm))
            yield from self._move_joints_steps(arm, q, RAKE_STEP_S, retract=False)
        # 6. lift, carry the rake back and set it on its rack
        tip = self.tip_position(arm)
        r_tip = max(float(np.hypot(*arm.to_local(tip)[:2])), RAKE_IN_R)
        yield from self.move_to_steps(arm, *self._polar(arm, r_tip, th, tip[2] + 0.025), duration=0.6, yaw=yaw_item)
        yield from self.move_to_steps(arm, *self._polar(arm, RAKE_IN_R, th, RAKE_HOVER_Z), duration=0.8, yaw=yaw_item)
        yield from self.move_to_steps(arm, *self._polar(arm, RAKE_IN_R, phi, RAKE_HOVER_Z), duration=1.2, yaw=yaw_rack)
        yield from self.move_to_steps(arm, *self._polar(arm, rack_r, phi, RAKE_HOVER_Z), duration=0.8, yaw=yaw_rack)
        yield from self.move_to_steps(arm, hx, hy, grip_z + 0.002, duration=0.8, yaw=yaw_rack)
        yield from self.set_gripper_steps(arm, True, opening=GRIPPER_RELEASE)
        yield from self.move_to_steps(arm, hx, hy, RAKE_HOVER_Z, duration=0.6, yaw=yaw_rack)
        arm.touch_ok = None
        return True

    def rake(self, name: str, arm: str | None = None) -> bool:
        a = self._arm(arm)
        return self._run_skill(a, "rake", self.rake_steps(a, name))

    # ------------------------------------------------------------ pose track

    def track_poses(self) -> None:
        """Start sampling body poses (for the 3D replay); `take_pose_frames` drains them."""
        self._pose_frames = []

    def _snap_pose(self) -> None:
        assert self._pose_frames is not None
        pose = np.hstack([self.data.xpos[1:], self.data.xquat[1:]])  # per body: x y z qw qx qy qz
        self._pose_frames.append([round(float(self.data.time), 3), *np.round(pose, 4).ravel().tolist()])

    def take_pose_frames(self) -> list[list[float]]:
        """Frames since the last call, ending with the current pose: [t, then 7 numbers per `pose_bodies` entry]."""
        if self._pose_frames is None:
            return []
        self._snap_pose()
        frames, self._pose_frames = self._pose_frames, []
        return frames

    # ---------------------------------------------------------------- render

    def render(self, camera: str | None = None) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=camera if camera else self._cam)
        return self._renderer.render()

    def render_png(self, camera: str | None = None) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.render(camera)).save(buf, format="PNG")
        return buf.getvalue()
