"""World: what is in the scene and what is true about it.

Finds the arms, trays and drawers in the model, resets a layout, and keeps two views of the scene apart: what the
agent observes (`observe`, through perception) and what is true (`truth`, for scoring and replay only). Also
records ground-truth events the agent never sees (contacts, IK residual, tracking error), the pose track for the 3D
replay, renders, and the live frame for the console.

The bottom of the simulator's layers (World → Control → Scheduler → Disturbances → TabletopSim; each layer calls
only the ones below it). It sets up the state every layer uses, and owns physics stepping: `_drive` runs one motion
to completion, a physics step per yield.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import mink
import mujoco
import numpy as np
from PIL import Image

from robomcp.robot.perception import Perception, make_perception
from robomcp.robot.sim.types import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_HOLDING_MIN, GRIPPER_OPEN, HOME_Q, LOOK_Q,
                               MODEL_DIR, POSE_EVERY, SCENES, TRAY_NAME, TRAY_SLOTS, Arm, Container, Drawer, Job,
                               ObjectState, SkillError, Steps)

# MuJoCo's default warning handler appends to MUJOCO_LOG.TXT in the working directory, and depth rendering warns
# on every frame here (ARB_clip_control unavailable). Run from the repo, that file kept changing and made
# `next dev` recompile and reload the open page thousands of times. Route warnings to logging instead.
mujoco.set_mju_user_warning(lambda msg: logging.getLogger("robomcp.mujoco").debug(msg))


class World:
    """Bottom layer: owns the instance's state (set up here, for every layer above) and the physics clock."""

    def __init__(self, record: bool = False, render_size: tuple[int, int] = (640, 480), scene: str | None = None):
        self.scene = scene or os.environ.get("ROBOMCP_SCENE", "tabletop")
        if self.scene not in SCENES:
            raise ValueError(f"unknown scene {self.scene!r}: {sorted(SCENES)}")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / SCENES[self.scene]))
        self.data = mujoco.MjData(self.model)
        self._ik_model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "so101.xml"))
        self._ik_config = mink.Configuration(self._ik_model)
        self._ik_limits = [mink.ConfigurationLimit(self._ik_model)]
        self._fk_data = mujoco.MjData(self._ik_model)  # forward kinematics at given joint angles (Control.gripper_rot)
        self.arms: dict[str, Arm] = self._find_arms()
        self._arm_of_body = {b: a for a in self.arms.values() for b in a.bodies}
        self._jobs: list[Job] = []  # running motions under the lockstep scheduler, in start order
        free = mujoco.mjtJoint.mjJNT_FREE
        self.objects = [self.model.body(i).name for i in range(self.model.nbody)
                        if self.model.body_jntnum[i] and self.model.jnt_type[self.model.body_jntadr[i]] == free]
        # Trays / totes: inner half-width, floor top and wall top, from their geoms. The primary one ("tray", or the
        # first) is what place_in_tray uses by default and what single-container scenes report as `tray`. A scene may
        # have none (Hanoi: pegs only); place_in_tray then fails with unknown_object.
        self.containers = self._find_containers()
        self.drawers = self._find_drawers()
        self.cell_rules = len(self.arms) > 1  # shifted grasp and stack-aware carry hover (primitives.pick_place)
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
        # Failure injection (Disturbances): probability that a placed object bounces out of the tray while the
        # motion still reports success (a silent failure, like an unreliable success signal on a real robot).
        self.slip = float(os.environ.get("ROBOMCP_SLIP", "0") or 0)
        # "immediate": the object is already out when the motion returns, so the returned scene shows it.
        # "delayed": it rolls off after the motion has returned, so the returned scene is stale.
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
        # slides back toward the arm that put it down, out of the other arms' reach, after the motion has returned.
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
        # that arm's current motion is meant to touch, and (multi-arm) one arm touching another. The agent never
        # sees these; it only feels a stall (`blocked`), and two arms can collide at 200 N without one.
        self.arm_bodies = set(self._arm_of_body)
        self._events = self._new_events()
        self._rng = random.Random(0)
        self.sensor_rng = np.random.default_rng(0)
        self.reported_infeasible: str | None = None  # set by the report_infeasible tool, read by task checks
        self.rule_violations: list[dict] = []  # task rules broken at some point (setup["rules"]), for scoring
        self._renderer = mujoco.Renderer(self.model, height=render_size[1], width=render_size[0])
        self._cam = mujoco.MjvCamera()
        if len(self.arms) == 1:
            self._cam.lookat[:] = [0.18, 0.05, 0.04]
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.55, 210, -30
        else:
            self._cam.lookat[:] = [*np.mean([a.base[:2] for a in self.arms.values()], axis=0), 0.04]
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.85, 240, -35
        self.reset()

    # ------------------------------------------------------------- model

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

    def _descends(self, body: int, root: int) -> bool:
        while body:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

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

    # ------------------------------------------------------------- reset

    def reset(self, layout: dict[str, tuple[float, ...]] | None = None, seed: int | None = None) -> None:
        """Layout: object → (x, y), (x, y, yaw) or (x, y, yaw, support_z): resting on a surface at support_z (a drawer
        floor, another item) instead of the table. Unlisted objects keep their model positions."""
        self._rng = random.Random(seed)
        self.sensor_rng = np.random.default_rng(seed)  # weighing and wrist-camera noise; apart from failure injection
        self._pending_bounce = None
        self._packed, self._pending_coworker = [], None
        self._table_places, self._pending_slide = 0, None
        for job in self._jobs:
            job.steps.close()
        self._jobs = []
        self._seen.clear()
        self.perception.reset(seed)
        self.reported_infeasible = None
        self.rule_violations = []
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

    # ----------------------------------------------------- objects and views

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

    def extent(self, name: str) -> tuple[float, float]:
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

    def half_height(self, name: str) -> float:
        """Resting height of an object's centre above its support, from its geometry (box, cylinder, sphere)."""
        return self.extent(name)[1]

    def object_state(self, name: str) -> ObjectState:
        """Ground truth. For scoring and failure injection only; motions act on perceived_state."""
        if name not in self.objects:
            raise SkillError(f"unknown object '{name}', known: {self.objects}", "unknown_object")
        return self._state(name, self.data.xpos[self.model.body(name).id])

    def detect(self) -> dict[str, np.ndarray]:
        """What perception sees now: object → estimated position (hidden objects absent)."""
        seen = self.perception.detect(self)
        self._seen.update(seen)
        return seen

    def perceived_state(self, name: str) -> ObjectState:
        """What perception estimates; motions aim at this, so perception error becomes execution error.

        An object hidden right now (under the arm) is taken from where perception last saw it, as a real
        pipeline plans from its latest observation; it may have moved since."""
        if name not in self.objects:
            raise SkillError(f"unknown object '{name}', known: {self.objects}", "unknown_object")
        seen = self.detect()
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
        seen = self.detect()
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
        """Record a task rule broken in the current resting state (after every motion and observation): with
        "no_larger_on_smaller", a block resting on a narrower one. Physics does not punish it (a 34 mm block stays on
        a 22 mm one), so it is checked here, from truth, the way a referee would."""
        if "no_larger_on_smaller" not in self.setup.get("rules", []):
            return
        pos = {n: self.data.xpos[self.model.body(n).id] for n in self.objects}
        for top in self.objects:
            for bottom in self.objects:
                if top == bottom:
                    continue
                (wt, ht), (wb, hb) = self.extent(top), self.extent(bottom)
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

    # ------------------------------------------------- ground-truth events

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

    # ------------------------------------------------------------- physics

    @property
    def step_count(self) -> int:
        """Physics steps since reset: the shared clock."""
        return round(self.data.time / self.model.opt.timestep)

    @staticmethod
    def settle_steps(steps: int) -> Steps:
        """Hold every control for `steps` physics steps."""
        yield from range(steps)

    def _drive(self, steps: Steps) -> Any:
        """Run one motion to completion on its own: a physics step for every yield. With one arm this steps in
        exactly the order the pre-scheduler code did (set controls, mj_step, _on_step(i)), so old logs replay."""
        while True:
            try:
                i = next(steps)
            except StopIteration as done:
                return done.value
            mujoco.mj_step(self.model, self.data)
            self._on_step(i)

    def _settle(self, steps: int) -> None:
        """Step physics with every control held (no scheduler: for reset, injected failures and probes)."""
        self._drive(self.settle_steps(steps))

    def _physics_step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self._on_step(self.step_count)

    # ----------------------------------------------- per-step side effects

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

    # ---------------------------------------------------------- pose track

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

    # -------------------------------------------------------------- render

    def render(self, camera: str | None = None) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=camera if camera else self._cam)
        return self._renderer.render()

    def render_png(self, camera: str | None = None) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.render(camera)).save(buf, format="PNG")
        return buf.getvalue()
