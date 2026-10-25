"""Perception: where the agent's view of object positions comes from.

The simulator knows the true pose of every object; a robot does not. Everything the agent sees, and every
skill target, goes through a Perception, so perception error turns into missed grasps the way it would on a
real arm (the grasp tolerance is about 6 mm, scripts/probe_grasp.py). Ground truth stays with the
environment for scoring.

Modes (`make_perception`):
- `oracle`: the true positions; the upper bound.
- `seg-depth`: top RGB-D camera with a perfect segmenter (MuJoCo's segmentation render), so only geometric
  and sensor error remain.
- `colour-depth`: the same camera, objects found by colour, as a simple real pipeline would.
Both camera modes back-project the mask through the depth image and take the top-face centre
(scripts/probe_depth.py: 1.0 mm mean error with a perfect mask). Objects the camera cannot see are absent.
Sensor error is configurable: depth noise and an extrinsic calibration offset (what we believe the camera
pose is vs where it is).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import mujoco
import numpy as np

if TYPE_CHECKING:
    from robomcp.sim import TabletopSim

CAMERA = "top"
WIDTH, HEIGHT = 640, 480
MIN_PIXELS = 20  # fewer mask pixels than this is not a detection
# A mostly hidden object is not reported: a 7% sliver under the hovering gripper put the estimate 13 mm off.
MIN_VISIBLE_FRACTION = 0.5
TOP_BAND_M = 0.003  # pixels within this of the highest point form the top face
# HSV saturation (max - min) / max: the beige table is ~0.14, an item's darkest face ~0.9. An absolute
# max - min threshold cannot do both: 60 dropped the can's shaded side, 40 let table pixels into the soap.
COLOUR_MIN_SATURATION = 0.35
COLOUR_MIN_VALUE = 60  # darker pixels have no reliable hue: the table in the arm's shadow read as yellow
# The colour image is anti-aliased and the segmentation is not, so the arm's outline falls just outside its
# mask: 134 yellow edge pixels became "soap" until the self-filter was padded.
SELF_FILTER_PAD_PX = 2
# Hue survives the lighting; chromaticity does not (red renders as 242/96/96 under the headlight).
COLOUR_MAX_HUE_DEG = 25.0  # hue distance from an object's reference colour


@dataclass
class Detection:
    position: np.ndarray  # x, y, z of the object centre, metres, base frame
    visible_fraction: float  # mask pixels / pixels the object would cover if fully visible


class Perception(Protocol):
    name: str

    def detect(self, sim: TabletopSim) -> dict[str, np.ndarray]:
        """Estimated position (x, y, z in metres, base frame) of each object the perception can see."""
        ...

    def reset(self, seed: int | None) -> None: ...

    def describe(self) -> dict: ...


class OraclePerception:
    """Perfect perception: the true positions. The upper bound that real detectors are compared against."""

    name = "oracle"

    def detect(self, sim: TabletopSim) -> dict[str, np.ndarray]:
        return {n: sim.data.xpos[sim.model.body(n).id].copy() for n in sim.objects}

    def reset(self, seed: int | None) -> None:
        pass

    def describe(self) -> dict:
        return {"mode": self.name}


@dataclass
class CameraPerception:
    """Top RGB-D camera: mask → back-projected points → top-face centre, per object."""

    mask: str = "seg"  # "seg" (perfect segmenter) or "colour"
    depth_noise_m: float = 0.0  # standard deviation of per-pixel depth noise
    extrinsic: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # believed-pose error: dx dy dz (m), yaw (deg)
    last: dict[str, Detection] = field(default_factory=dict)  # details of the latest detect()

    def __post_init__(self) -> None:
        self.name = f"{self.mask}-depth"
        self._rng = np.random.default_rng(0)
        self._renderer: mujoco.Renderer | None = None

    def reset(self, seed: int | None) -> None:
        self._rng = np.random.default_rng(seed)  # same seed, same noise: replay stays deterministic

    def describe(self) -> dict:
        return {"mode": self.name, "depth_noise_m": self.depth_noise_m, "extrinsic": list(self.extrinsic)}

    def _render(self, sim: TabletopSim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
        r = self._renderer
        r.update_scene(sim.data, camera=CAMERA)
        rgb = r.render().astype(np.int16)
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render()[..., 0].copy()
        r.disable_segmentation_rendering()
        return rgb, depth, seg

    def _believed_camera(self, sim: TabletopSim) -> tuple[np.ndarray, np.ndarray, float]:
        cam = sim.model.camera(CAMERA).id
        pos = sim.data.cam_xpos[cam] + np.array(self.extrinsic[:3])
        a = np.radians(self.extrinsic[3])
        yaw = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rot = yaw @ sim.data.cam_xmat[cam].reshape(3, 3)
        f = (HEIGHT / 2) / np.tan(np.radians(sim.model.cam_fovy[cam]) / 2)
        return pos, rot, f

    def _masks(self, sim: TabletopSim, rgb: np.ndarray, seg: np.ndarray) -> dict[str, np.ndarray]:
        if self.mask == "seg":
            return {n: np.isin(seg, np.flatnonzero(sim.model.geom_bodyid == sim.model.body(n).id))
                    for n in sim.objects}
        # Colour: each saturated pixel goes to the object whose reference hue is nearest, if close enough.
        # The robot's own pixels are removed first (self-filtering: a robot knows its geometry and joint angles,
        # real pipelines render it from the kinematics): the SO-101 is yellow, hue 48 deg vs 52 for the soap.
        robot = _dilate(np.isin(seg, np.flatnonzero(np.isin(sim.model.geom_bodyid, list(sim.arm_bodies)))),
                        SELF_FILTER_PAD_PX)
        mx = rgb.max(axis=2).clip(min=1)
        saturated = ((mx - rgb.min(axis=2)) / mx > COLOUR_MIN_SATURATION) & (mx >= COLOUR_MIN_VALUE) & ~robot
        hue = _hue(rgb.astype(float))
        refs = [_hue(255 * sim.model.geom_rgba[_object_geom(sim, n)][None, None, :3]).item() for n in sim.objects]
        dist = np.stack([np.abs((hue - r + 180) % 360 - 180) for r in refs])
        nearest = dist.argmin(axis=0)
        ok = saturated & (dist.min(axis=0) < COLOUR_MAX_HUE_DEG)
        return {n: ok & (nearest == i) for i, n in enumerate(sim.objects)}

    def detect(self, sim: TabletopSim) -> dict[str, np.ndarray]:
        rgb, depth, seg = self._render(sim)
        if self.depth_noise_m:
            depth = depth + self._rng.normal(0.0, self.depth_noise_m, depth.shape)
        pos, rot, f = self._believed_camera(sim)
        self.last = {}
        for name, mask in self._masks(sim, rgb, seg).items():
            v, u = np.nonzero(mask)
            if len(v) < MIN_PIXELS:
                continue
            d = depth[v, u]
            cam_pts = np.stack([(u - WIDTH / 2 + 0.5) / f * d, -(v - HEIGHT / 2 + 0.5) / f * d, -d], axis=1)
            pts = cam_pts @ rot.T + pos
            top = pts[pts[:, 2] > pts[:, 2].max() - TOP_BAND_M]
            half = _half_height(sim, name)
            centre = np.array([*top[:, :2].mean(axis=0), top[:, 2].mean() - half])
            footprint = (np.median(d) / f) ** 2  # m² per pixel at the object's depth
            full = _top_area(sim, name) / footprint
            visible = min(1.0, len(v) / full)
            if visible >= MIN_VISIBLE_FRACTION:
                self.last[name] = Detection(centre, round(float(visible), 2))
        return {n: det.position for n, det in self.last.items()}


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    out = mask.copy()
    for dv in range(-px, px + 1):
        for du in range(-px, px + 1):
            out |= np.roll(np.roll(mask, dv, axis=0), du, axis=1)
    return out


def _hue(rgb: np.ndarray) -> np.ndarray:
    """HSV hue in degrees of an (..., 3) RGB array."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    c = np.where(mx > mn, mx - mn, 1.0)
    h = np.where(mx == r, (g - b) / c % 6, np.where(mx == g, (b - r) / c + 2, (r - g) / c + 4))
    return h * 60.0


def _object_geom(sim: TabletopSim, name: str) -> int:
    return int(np.flatnonzero(sim.model.geom_bodyid == sim.model.body(name).id)[0])


def _half_height(sim: TabletopSim, name: str) -> float:
    return sim.half_height(name)


def _top_area(sim: TabletopSim, name: str) -> float:
    """Area the object shows the top camera when upright: a box's top face, a cylinder's or sphere's disc."""
    g = _object_geom(sim, name)
    size = sim.model.geom_size[g]
    if int(sim.model.geom_type[g]) == mujoco.mjtGeom.mjGEOM_BOX.value:
        return float(4 * size[0] * size[1])
    return float(np.pi * size[0] ** 2)


def make_perception(mode: str = "oracle", depth_noise_m: float = 0.0,
                    extrinsic: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)) -> Perception:
    if mode == "oracle":
        return OraclePerception()
    if mode in ("seg-depth", "colour-depth"):
        return CameraPerception(mask=mode.split("-")[0], depth_noise_m=depth_noise_m, extrinsic=extrinsic)
    raise ValueError(f"unknown perception mode {mode!r}: oracle, seg-depth, colour-depth")
