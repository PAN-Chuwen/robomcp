"""Probe: how well does a camera estimate cube positions, compared with the 6 mm grasp budget?

Top camera RGB-D (MuJoCo depth render), mask → back-project pixels → top-face centre. Masks from MuJoCo's
segmentation render (a perfect segmenter: isolates geometric error) or from a colour threshold (what a
simple real pipeline does). Then with realistic sensor error: depth noise and a camera extrinsic offset.

    uv run python scripts/probe_depth.py
"""
import mujoco
import numpy as np

from robomcp.robot.primitives.pick_place import APPROACH_HEIGHT
from robomcp.robot.sim import TabletopSim

W, H = 640, 480
RNG = np.random.default_rng(0)
LAYOUTS = [{"red_cube": (0.20, 0.08), "green_cube": (0.24, -0.02), "blue_cube": (0.18, -0.09)},
           {"red_cube": (0.15, -0.05), "green_cube": (0.27, 0.06), "blue_cube": (0.22, -0.11)},
           {"red_cube": (0.26, -0.10), "green_cube": (0.17, 0.02), "blue_cube": (0.23, 0.09)}]
COLOURS = {"red_cube": (0, 1, 2), "green_cube": (1, 0, 2), "blue_cube": (2, 0, 1)}  # dominant, other, other


def camera(sim: TabletopSim, name: str = "top"):
    cam = sim.model.camera(name).id
    f = (H / 2) / np.tan(np.radians(sim.model.cam_fovy[cam]) / 2)
    return sim.data.cam_xpos[cam].copy(), sim.data.cam_xmat[cam].reshape(3, 3).copy(), f


def back_project(depth, mask, pos, rot, f):
    v, u = np.nonzero(mask)
    d = depth[v, u]
    pts_cam = np.stack([(u - W / 2 + 0.5) / f * d, -(v - H / 2 + 0.5) / f * d, -d], axis=1)
    return pts_cam @ rot.T + pos


def estimate(pts):
    """Top-face centre: the highest pixels (within 3 mm of the top) give x, y; z is the cube centre below them."""
    if len(pts) < 20:
        return None
    top = pts[pts[:, 2] > pts[:, 2].max() - 0.003]
    return np.array([*top[:, :2].mean(axis=0), top[:, 2].mean() - 0.012])


def run(sim, layout, *, colour_mask=False, depth_sigma=0.0, extrinsic=None, hover_over=None):
    sim.reset(layout)
    if hover_over:
        x, y, z = sim.object_state(hover_over).position
        sim.move_to(x, y, z + APPROACH_HEIGHT)
    r = mujoco.Renderer(sim.model, H, W)
    r.update_scene(sim.data, camera="top")
    rgb = r.render().astype(int)
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    seg = r.render()[..., 0].copy()
    r.close()
    depth = depth + RNG.normal(0, depth_sigma, depth.shape) if depth_sigma else depth
    pos, rot, f = camera(sim)
    if extrinsic:  # the calibration we believe differs from the true camera pose
        dpos, dang = extrinsic
        pos = pos + dpos
        a = np.radians(dang)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ rot
    errs = {}
    for name in layout:
        if colour_mask:
            c, o1, o2 = COLOURS[name]
            mask = (rgb[..., c] > 110) & (rgb[..., c] > rgb[..., o1] + 50) & (rgb[..., c] > rgb[..., o2] + 50)
        else:
            body = sim.model.body(name).id  # segmentation pixels hold geom ids
            mask = np.isin(seg, np.flatnonzero(sim.model.geom_bodyid == body))
        est = estimate(back_project(depth, mask, pos, rot, f))
        truth = np.array(sim.object_state(name).position)
        errs[name] = None if est is None else float(np.linalg.norm(est[:2] - truth[:2]) * 1000)
    return errs


def report(label, **kw):
    sim = TabletopSim()
    errs = [e for lay in LAYOUTS for e in run(sim, lay, **kw).values()]
    seen = [e for e in errs if e is not None]
    lost = len(errs) - len(seen)
    print(f"{label:<44} xy error mm: mean {np.mean(seen):4.1f}  max {np.max(seen):4.1f}  "
          f"not detected {lost}/{len(errs)}" if seen else f"{label:<44} nothing detected")


report("segmentation mask, ideal depth")
report("colour threshold, ideal depth", colour_mask=True)
report("colour threshold, depth noise 2 mm", colour_mask=True, depth_sigma=0.002)
report("colour, noise 2 mm, extrinsic 3 mm + 0.5 deg", colour_mask=True, depth_sigma=0.002,
       extrinsic=(np.array([0.003, -0.002, 0.0]), 0.5))
report("colour, gripper hovering over red_cube", colour_mask=True, hover_over="red_cube")
