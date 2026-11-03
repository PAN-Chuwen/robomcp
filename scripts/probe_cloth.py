"""Probe: can the SO-101 jaws handle a MuJoCo flex cloth, and what does a cloth cost in sim speed?

Adds a square flexcomp cloth to the tabletop and measures (1) sim speed with and without it,
(2) whether pinching a flat corner at several tip heights lifts it, (3) penetration of the jaws into the cloth.

    uv run python scripts/probe_cloth.py
"""
import time

import mujoco
import numpy as np

from robomcp.robot.sim import MODEL_DIR, TabletopSim

CLOTH_CENTRE = (0.20, 0.0)
SIDE = 0.12


def cloth_xml(count: int, radius: float) -> str:
    spacing = SIDE / (count - 1)
    return f"""
    <flexcomp name="cloth" type="grid" count="{count} {count} 1" spacing="{spacing} {spacing} {spacing}"
      pos="{CLOTH_CENTRE[0]} {CLOTH_CENTRE[1]} {radius + 0.001}" radius="{radius}" dim="2" mass="0.02">
      <contact condim="3" solref="0.003 1" selfcollide="none" friction="1.0"/>
      <edge damping="0.001"/>
      <elasticity young="3e5" poisson="0" thickness="1e-3" damping="0.001"/>
    </flexcomp>"""


def build(sim: TabletopSim, count: int | None, radius: float = 0.002) -> None:
    xml = (MODEL_DIR / "scene.xml").read_text()
    if count:
        xml = xml.replace("<worldbody>", "<worldbody>" + cloth_xml(count, radius), 1)
    spec = mujoco.MjSpec.from_string(xml)
    spec.meshdir = str(MODEL_DIR / "assets")
    # the include is resolved relative to the working directory for from_string; point it at the model dir
    sim.model = spec.compile()
    sim.data = mujoco.MjData(sim.model)


def speed(sim: TabletopSim, steps: int = 400) -> float:
    t = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(sim.model, sim.data)
    return steps * sim.model.opt.timestep / (time.perf_counter() - t)  # x real time


def corner_vertices(sim: TabletopSim) -> np.ndarray:
    f = 0  # the only flex in the scene
    adr, n = sim.model.flex_vertadr[f], sim.model.flex_vertnum[f]
    return sim.data.flexvert_xpos[adr : adr + n]


def pinch(sim: TabletopSim, tip_z: float) -> tuple[float, float]:
    """Pinch the corner nearest the arm at height tip_z, lift; return (corner lift in mm, max cloth lift)."""
    v = corner_vertices(sim)
    corner = v[np.argmin(np.hypot(v[:, 0], v[:, 1]))].copy()
    sim.set_gripper(True)
    sim.move_to(corner[0], corner[1], 0.07)
    sim.move_to(corner[0], corner[1], tip_z, duration=0.8)
    sim.set_gripper(False)
    sim.move_to(corner[0], corner[1], 0.07, duration=0.8)
    v = corner_vertices(sim)
    i = np.argmin(np.hypot(v[:, 0] - corner[0], v[:, 1] - corner[1]))
    return (v[i, 2] - corner[2]) * 1000, (v[:, 2].max() - corner[2]) * 1000


if __name__ == "__main__":
    import os

    os.chdir(MODEL_DIR)  # so <include file="so101.xml"/> resolves for from_string
    sim = TabletopSim()
    build(sim, None)
    sim.reset()
    print(f"no cloth: {speed(sim):.1f}x real time")
    for count in (9, 15, 21):  # noqa: B007
        build(sim, count)
        sim.reset()
        sim._settle(200)
        print(f"cloth {count}x{count}: {speed(sim):.1f}x real time, nflexvert={sim.model.nflexvert}")
    build(sim, 15)
    for tip_z in (0.010, 0.006, 0.003, 0.001):
        sim.reset()
        sim._settle(200)
        lift, top = pinch(sim, tip_z)
        print(f"pinch at tip z={tip_z * 1000:.0f} mm: corner lifted {lift:.0f} mm, highest vertex {top:.0f} mm,"
              f" holding={sim.gripper_holding()}")
