"""MuJoCo tabletop simulation of an SO-101 arm with pick/place skills."""

from __future__ import annotations

import io
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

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
SCENES = {"tabletop": "scene.xml", "kitting": "kitting.xml", "clutter": "clutter.xml"}
POSE_EVERY = 8  # physics steps between pose frames: 25 Hz at the 5 ms timestep
# A joint that ends a move this far from its target was stopped by something. Free moves end within
# 0.0007 rad, scraping a wall 0.0023 rad, a blocked approach 0.22-0.44 rad short.
TRACKING_LIMIT_RAD = 0.02
# Largest IK position residual a skill accepts: the grasp succeeds within ~6 mm of the cube centre.
IK_MAX_RESIDUAL_M = 0.004


@dataclass
class ObjectState:
    name: str
    position: tuple[float, float, float]
    in_tray: bool
    lifted: bool


class SkillError(RuntimeError):
    """A skill could not be executed. `code` names the cause for harnesses and evals:

    unknown_object, not_detected, already_holding, not_holding, grasp_missed, dropped,
    tray_full, unreachable (no IK solution within IK_MAX_RESIDUAL_M), blocked (the arm stalled).
    """

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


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
        self._site = "gripperframe"
        self._arm_qadr = [self.model.joint(j).qposadr[0] for j in ARM_JOINTS]
        self._grip_qadr = self.model.joint("gripper").qposadr[0]
        free = mujoco.mjtJoint.mjJNT_FREE
        self.objects = [self.model.body(i).name for i in range(self.model.nbody)
                        if self.model.body_jntnum[i] and self.model.jnt_type[self.model.body_jntadr[i]] == free]
        # Tray (or tote): inner half-width, floor top and wall top, from its geoms.
        tray = self.model.body(TRAY_NAME).id
        geoms = np.flatnonzero(self.model.geom_bodyid == tray)
        floor = self.model.geom("tray_floor").id
        self.tray_half = float(self.model.geom_size[floor][0]) - 0.002
        self.tray_floor_z = float(self.model.geom_pos[floor][2] + self.model.geom_size[floor][2])
        self.tray_wall_z = float(max(self.model.geom_pos[g][2] + self.model.geom_size[g][2] for g in geoms))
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
        extrinsic = os.environ.get("ROBOMCP_EXTRINSIC")
        self.perception: Perception = make_perception(
            os.environ.get("ROBOMCP_PERCEPTION", "oracle"), float(os.environ.get("ROBOMCP_DEPTH_NOISE_M", "0") or 0),
            tuple(float(v) for v in extrinsic.split(",")) if extrinsic else (0.0, 0.0, 0.0, 0.0))  # type: ignore[arg-type]
        self._seen: dict[str, np.ndarray] = {}  # last position perception reported for each object
        # Pose track for 3D replay: world pose of every body, sampled while the sim steps. None = not tracking.
        self.pose_bodies = [self.model.body(i).name for i in range(1, self.model.nbody)]
        self._pose_frames: list[list[float]] | None = None
        # Contact monitor (ground truth, for the episode log): arm bodies touching anything other than the object
        # the current skill is meant to touch. The agent never sees these; it only feels a stall (`blocked`).
        base = self.model.body("base").id
        self.arm_bodies = {i for i in range(self.model.nbody) if self._descends(i, base)}
        self._touch_ok: str | None = None  # the object the current skill grasps or carries
        self._events = self._new_events()
        self._rng = random.Random(0)
        self._renderer = mujoco.Renderer(self.model, height=render_size[1], width=render_size[0])
        self._cam = mujoco.MjvCamera()
        self._cam.lookat[:] = [0.18, 0.05, 0.04]
        self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.55, 210, -30
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self, layout: dict[str, tuple[float, ...]] | None = None, seed: int | None = None) -> None:
        """Layout: object → (x, y) or (x, y, yaw); unlisted objects keep their model positions."""
        self._rng = random.Random(seed)
        self._pending_bounce = None
        self._packed, self._pending_coworker = [], None
        self._touch_ok = None
        self._seen.clear()
        self.perception.reset(seed)
        self.reported_infeasible: str | None = None  # set by the report_infeasible tool, read by task checks
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm_qadr] = HOME_Q
        self.data.qpos[self._grip_qadr] = GRIPPER_OPEN
        self.data.ctrl[:5] = HOME_Q
        self.data.ctrl[5] = GRIPPER_OPEN
        for name, pose in (layout or {}).items():
            x, y, yaw = (*pose, 0.0)[:3]
            adr = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
            self.data.qpos[adr : adr + 7] = [x, y, self.half_height(name), np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for i, name in enumerate(self.setup.get("in_tray", [])):
            tray = self.model.body(TRAY_NAME).pos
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
        tray = self.data.xpos[self.model.body(TRAY_NAME).id]
        inside = abs(p[0] - tray[0]) < self.tray_half and abs(p[1] - tray[1]) < self.tray_half
        resting_z = self.half_height(name)
        in_tray = bool(inside and p[2] < self.tray_floor_z + resting_z + 0.02)
        x, y, z = (round(float(v), 4) for v in p)
        return ObjectState(name, (x, y, z), in_tray, bool(p[2] > resting_z + 0.018 and not in_tray))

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
        width = 2 * self._extent(name)[0]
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

    def _scene(self, states: list[ObjectState], holding: str | bool | None) -> dict:
        tray = self.data.xpos[self.model.body(TRAY_NAME).id]
        objects = [vars(s) for s in states]
        # Derived relation computed in code: models misjudge distances when comparing raw coordinates.
        for o in objects:
            o["distance_to_tray_m"] = round(float(np.hypot(o["position"][0] - tray[0], o["position"][1] - tray[1])), 3)
        return {
            "objects": objects,
            "tray": {"position": tuple(round(float(v), 4) for v in tray), "size_m": round(2 * self.tray_half + 0.004, 3)},
            "gripper": {
                "position": tuple(round(float(v), 4) for v in self.tip_position()),
                "opening": round(float(self.data.qpos[self._grip_qadr]), 3),
                "holding": holding,
            },
        }

    def observe(self) -> dict:
        """The agent's view: what perception sees now, and proprioception (holding is a bool: the gripper cannot
        tell what). Objects the camera cannot see are absent; camera modes add each object's visible fraction."""
        seen = self._detect()
        scene = self._scene([self._state(n, p) for n, p in seen.items()], self.gripper_holding())
        details = getattr(self.perception, "last", {})
        for o in scene["objects"]:
            if o["name"] in details:
                o["visible_fraction"] = details[o["name"]].visible_fraction
        return scene

    def truth(self) -> dict:
        """The true scene, same shape as observe(); holding names the object."""
        return {**self._scene([self.object_state(n) for n in self.objects], self.held_object()),
                "reported_infeasible": self.reported_infeasible}

    def tip_position(self) -> np.ndarray:
        return self.data.site_xpos[self.model.site(self._site).id].copy()

    def gripper_holding(self) -> bool:
        """Proprioceptive grasp signal: a closed jaw that stalled before fully closing is holding something."""
        return bool(self.data.ctrl[5] == GRIPPER_CLOSED and self.data.qpos[self._grip_qadr] > GRIPPER_HOLDING_MIN)

    def held_object(self) -> str | None:
        """Ground truth: which object is in the gripper."""
        tip = self.tip_position()
        for n in self.objects:
            p = self.data.xpos[self.model.body(n).id]
            if np.linalg.norm(p - tip) < 0.03 and p[2] > self.half_height(n) + 0.013:
                return n
        return None

    # ------------------------------------------------------------- kinematics

    def solve_ik(self, position, yaw: float | None = None, iters: int = 300) -> np.ndarray:
        """Joint angles that put the gripper tip at `position`, pointing straight down."""
        position = np.asarray(position, dtype=float)
        theta = np.arctan2(position[1], position[0]) if yaw is None else yaw
        x_axis = np.array([0.0, 0.0, -1.0])
        y_axis = np.array([-np.sin(theta), np.cos(theta), 0.0])
        rot = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        target = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), position)

        q = np.zeros(self._ik_model.nq)
        q[:5] = self.data.qpos[self._arm_qadr]
        self._ik_config.update(q)
        # 5 DOF cannot hold "straight down" at every yaw; a low orientation weight trades a few degrees of tilt
        # for millimetres of position, which is what a grasp needs (0.2 left up to 9.9 mm, 0.05 leaves <= 5.5 mm).
        task = mink.FrameTask(self._site, "site", position_cost=1.0, orientation_cost=0.05)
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

    def _settle(self, steps: int) -> None:
        for i in range(steps):
            mujoco.mj_step(self.model, self.data)
            self._on_step(i)

    def _descends(self, body: int, root: int) -> bool:
        while body:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

    @staticmethod
    def _new_events() -> dict:
        return {"contacts": {}, "ik_residual_mm": 0.0, "tracking_error_rad": 0.0}

    def _monitor_contacts(self) -> None:
        force = np.zeros(6)
        for k, c in enumerate(self.data.contact[: self.data.ncon]):
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if (b1 in self.arm_bodies) == (b2 in self.arm_bodies):
                continue
            arm, other = (b1, b2) if b1 in self.arm_bodies else (b2, b1)
            other_name = self.model.body(other).name or "table"
            if other_name == self._touch_ok:
                continue
            mujoco.mj_contactForce(self.model, self.data, k, force)
            key = f"{self.model.body(arm).name}|{other_name}"
            seen = self._events["contacts"].setdefault(key, [0, 0.0])
            seen[0] += 1
            seen[1] = max(seen[1], round(float(force[0]), 2))

    def take_events(self) -> dict:
        """What happened during the last call, for the episode log: arm contacts (steps, peak normal force in N),
        the largest IK residual and joint tracking error. Resets the record."""
        ev, self._events = self._events, self._new_events()
        ev["contacts"] = [{"arm": k.split("|")[0], "other": k.split("|")[1], "steps": n, "peak_n": f}
                          for k, (n, f) in sorted(ev["contacts"].items())]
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

    def _move_joints(self, q_target: np.ndarray, duration: float = 1.0, retract: bool = True) -> None:
        q_start = self.data.ctrl[:5].copy()
        n = max(int(duration / self.model.opt.timestep), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)  # smoothstep
            self.data.ctrl[:5] = q_start + s * (q_target - q_start)
            mujoco.mj_step(self.model, self.data)
            self._on_step(i)
        self._settle(60)
        # Proprioception, as on a real arm: a joint left far behind its target was stopped by something.
        lag = np.abs(self.data.qpos[self._arm_qadr] - q_target)
        self._events["tracking_error_rad"] = max(self._events["tracking_error_rad"], round(float(lag.max()), 4))
        if lag.max() > TRACKING_LIMIT_RAD:
            joint = ARM_JOINTS[int(lag.argmax())]
            self.data.ctrl[:5] = self.data.qpos[self._arm_qadr]  # hold where it stopped instead of pushing on
            self._settle(20)
            if retract:
                self._back_off(q_start)
            raise SkillError(f"blocked: {joint} stopped {lag.max():.2f} rad short of its target; "
                             "something is in the way", "blocked")

    def _back_off(self, q_start: np.ndarray, duration: float = 0.6) -> None:
        """After a stall, go back the way the arm came, as a real arm retracts along its approach after contact.
        Moving on from where it stopped (to the look pose, say) swept the jaw sideways through the obstacle: a box
        behind the cube survived the stalled pick in 10 / 10 seeds and fell on the next move in 7 / 10."""
        q_from = self.data.qpos[self._arm_qadr].copy()
        n = max(int(duration / self.model.opt.timestep), 1)
        for i in range(1, n + 1):
            s = i / n
            self.data.ctrl[:5] = q_from + s * s * (3 - 2 * s) * (q_start - q_from)
            mujoco.mj_step(self.model, self.data)
            self._on_step(i)
        self._settle(40)

    def move_to(self, x: float, y: float, z: float, duration: float = 1.0, retract: bool = True) -> None:
        self._move_joints(self.solve_ik([x, y, z]), duration, retract)

    def set_gripper(self, open_: bool, opening: float = GRIPPER_OPEN) -> None:
        self.data.ctrl[5] = opening if open_ else GRIPPER_CLOSED
        self._settle(120)

    def go_home(self) -> None:
        self._move_joints(HOME_Q, 1.2)

    def look_pose(self) -> None:
        """Raise the arm out of the top camera's view (keeps holding whatever it holds)."""
        self._move_joints(LOOK_Q, 1.2)

    # ----------------------------------------------------------------- skills

    def pick(self, name: str) -> bool:
        state = self.perceived_state(name)
        if self.gripper_holding():
            raise SkillError("gripper is already holding an object; place it first", "already_holding")
        x, y, z = state.position
        self._touch_ok = name
        self.set_gripper(True, opening=self.pre_grasp_opening(name))
        self.move_to(x, y, z + APPROACH_HEIGHT)
        self.move_to(x, y, z + 0.002, duration=0.8)
        self.set_gripper(False)
        self.move_to(x, y, z + APPROACH_HEIGHT, duration=0.8)
        if not self.gripper_holding():
            raise SkillError(f"grasp missed: the gripper closed fully at {name}'s position, nothing is held",
                             "grasp_missed")
        return True

    def place(self, x: float, y: float, support_z: float = 0.0) -> None:
        if not self.gripper_holding():
            raise SkillError("place needs an object in the gripper; pick one first", "not_holding")
        held = self.held_object()
        self._touch_ok = held
        self.move_to(x, y, 0.012 + APPROACH_HEIGHT)
        if not self.gripper_holding():
            # Proprioception again: the jaw closed past the holding angle on the way, so the object slipped out.
            # Measuring the offset on it anyway aimed a placement 578 mm away (a soap flung across the table).
            raise SkillError("dropped: the object slipped out of the gripper on the way to the target", "dropped")
        if held:
            # Aim the object, not the tip: the cube sits off-centre in the grip, and the offset turns
            # with the wrist (5-DOF: yaw follows the base pan), so measure it here above the target.
            off = self.data.xpos[self.model.body(held).id][:2] - self.tip_position()[:2]
            if np.hypot(*off) > 0.03:  # a held item is within ~3 cm of the tip; anything else is not in the grip
                off = np.zeros(2)
            x, y = x - float(off[0]), y - float(off[1])
            self.move_to(x, y, 0.012 + APPROACH_HEIGHT, duration=0.4)
        release_z = support_z + (self.half_height(held) if held else 0.012) + RELEASE_GAP
        try:
            self.move_to(x, y, release_z, duration=0.8, retract=False)  # touching down is the point: stay there
        except SkillError as e:
            # Guarded descent: the object can sit lower in the grip than planned (a 40 g can slides 11 mm
            # while lifted), so stalling on the way down means it touched down. Release there.
            if e.code != "blocked":
                raise
        # Open just enough to let go: a full swing of the moving jaw knocks over neighbouring cubes.
        self.set_gripper(True, opening=GRIPPER_RELEASE)
        self.move_to(x, y, 0.012 + APPROACH_HEIGHT, duration=0.6)
        if held is None:
            return
        if self.slip and self._rng.random() < self.slip:
            if self.slip_mode == "delayed":
                self._pending_bounce = held
            else:
                self._bounce_out(held)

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

    def _bounce_out(self, name: str) -> None:
        """Silent failure: move the just-placed object off the tray; the caller is not told."""
        tray = self.data.xpos[self.model.body(TRAY_NAME).id]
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
        self._settle(60)

    def place_in_tray(self) -> None:
        """Place the held object in the free tray slot farthest from the cubes already there.

        Cubes collide, so each needs its own spot; earlier cubes drift a few mm, hence "farthest".
        """
        tray = self.data.xpos[self.model.body(TRAY_NAME).id]
        seen = self.observe()["objects"]
        taken = [o["position"] for o in seen if o["in_tray"]]  # the held object is lifted, never in_tray
        slots = [(float(tray[0] + fx * self.tray_half), float(tray[1] + fy * self.tray_half)) for fx, fy in TRAY_SLOTS]
        clearance = [min((np.hypot(x - p[0], y - p[1]) for p in taken), default=1.0) for x, y in slots]
        best = int(np.argmax(clearance))
        if clearance[best] < 0.03:
            raise SkillError("tray is full", "tray_full")
        held = self.held_object()
        self.place(*slots[best], support_z=self.tray_floor_z)
        if held and self.object_state(held).in_tray:
            self._packed.append(held)
            if self.coworker_after and len(self._packed) == self.coworker_after:
                self._pending_coworker = self._packed[0]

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
