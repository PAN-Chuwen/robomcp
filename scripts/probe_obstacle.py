"""Probe: what the current motion does around obstacles, and what it touches without any.

Skills interpolate joints linearly between IK endpoints; nothing checks the swept path. This measures
(1) unintended contacts in the plain scene, (2) contacts with a fixed wall placed between a cube and the
tray at several heights, and whether the task still succeeds.

    uv run python scripts/probe_obstacle.py
"""
import mujoco
import numpy as np

from robomcp.robot.sim import TabletopSim, SkillError

LAYOUT = {"red_cube": (0.20, 0.08), "green_cube": (0.24, -0.02), "blue_cube": (0.18, -0.09)}


def with_wall(sim: TabletopSim, height: float | None) -> None:
    """Swap in a scene with a fixed wall halfway between the red cube and the tray (no joints: qpos unchanged)."""
    spec = mujoco.MjSpec.from_file(_scene_path())
    if height is not None:
        a, b = np.array(LAYOUT["red_cube"]), np.array([0.12, 0.20])
        mid, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        body = spec.worldbody.add_body(name="wall", pos=[mid[0], mid[1], height / 2])
        yaw = np.arctan2(d[1], d[0])  # wall thin along the path, wide across it
        body.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        body.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005, 0.04, height / 2],
                      rgba=[0.6, 0.5, 0.3, 1], contype=1, conaffinity=3)
    sim.model = spec.compile()
    sim.data = mujoco.MjData(sim.model)


def _scene_path() -> str:
    from robomcp.robot.sim import MODEL_DIR
    return str(MODEL_DIR / "scene.xml")


def arm_bodies(model) -> set[int]:
    base = model.body("base").id
    return {i for i in range(model.nbody) if _descends(model, i, base)}


def _descends(model, i: int, root: int) -> bool:
    while i != 0:
        if i == root:
            return True
        i = model.body_parentid[i]
    return False


def run(height: float | None):
    sim = TabletopSim()
    with_wall(sim, height)
    sim.reset(LAYOUT)
    m, arm = sim.model, arm_bodies(sim.model)
    name = lambda b: m.body(b).name  # noqa: E731
    touched: dict[tuple[str, str], int] = {}
    on_step = sim._on_step

    def count(i):
        on_step(i)
        for c in sim.data.contact[: sim.data.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if {name(b1), name(b2)} == {"red_cube", "wall"}:  # the carried cube hitting the wall
                touched[("red_cube (held)", "wall")] = touched.get(("red_cube (held)", "wall"), 0) + 1
                continue
            if (b1 in arm) == (b2 in arm):
                continue
            arm_b, other = (b1, b2) if b1 in arm else (b2, b1)
            if name(other) in ("red_cube",):  # the grasp target is meant to be touched
                continue
            key = (name(arm_b), name(other) or "table")
            touched[key] = touched.get(key, 0) + 1

    sim._on_step = count
    err = None
    try:
        sim.pick("red_cube")
        sim.place_in_tray()
    except SkillError as e:
        err = str(e)
    ok = sim.object_state("red_cube").in_tray
    return ok, err, touched


for h in (None, 0.03, 0.06, 0.09, 0.12):
    ok, err, touched = run(h)
    label = "no wall" if h is None else f"wall {h * 100:.0f} cm"
    print(f"{label:>10}: in_tray={ok} err={err}")
    for (a, o), n in sorted(touched.items(), key=lambda kv: -kv[1]):
        print(f"            {a:>18} vs {o:<12} {n} steps")
