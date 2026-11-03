"""Probe: does an object slip out of the grasp on its own, by friction, mass and move speed?

Replaces scripted slip with physics: if nothing slips at the skill speeds, a "slippery item" adds nothing.
Item properties are changed through MjSpec and recompiled: editing MjModel mass at runtime leaves derived
constants stale and the sim goes NaN. The gripper's collision geoms have priority 1 and friction 1, so an
item's own friction only counts if it has a higher priority (2 here).

    uv run python scripts/probe_slip.py
"""
import mujoco

from robomcp.robot.sim import MODEL_DIR, SkillError, TabletopSim

LAYOUT = {"red_cube": (0.20, 0.08), "green_cube": (0.24, -0.08), "blue_cube": (0.15, -0.10)}


def trial(friction: float, mass: float, speed: float) -> str:
    sim = TabletopSim()
    spec = mujoco.MjSpec.from_file(str(MODEL_DIR / "scene.xml"))
    geom = spec.geom("red_cube")
    geom.mass, geom.priority, geom.friction[0] = mass, 2, friction
    sim.model = spec.compile()
    sim.data = mujoco.MjData(sim.model)
    move = sim.move_joints_steps  # every motion moves through this step generator
    sim.move_joints_steps = (  # type: ignore[method-assign]
        lambda arm, q, duration=1.0, retract=True: move(arm, q, duration / speed, retract))
    sim.reset(LAYOUT)
    try:
        sim.pick("red_cube")
        sim.place_in_tray()
    except SkillError as e:
        return e.code
    return "in tray" if sim.object_state("red_cube").in_tray else "dropped"


print("friction  mass(g)  speed 1x/2x/4x → outcome")
for friction in (0.5, 0.2, 0.1):
    for mass in (0.02, 0.1, 0.2):
        row = [trial(friction, mass, s) for s in (1, 2, 4)]
        print(f"{friction:>8}  {mass * 1000:>6.0f}   {' / '.join(row)}")
