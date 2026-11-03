"""Pick an object up and put it down: on the table, in a tray, on another object."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robomcp.robot.sim.types import GRIPPER_RELEASE, TRAY_SLOTS, Arm, SkillError, Steps

if TYPE_CHECKING:
    from robomcp.robot.sim import TabletopSim

APPROACH_HEIGHT = 0.07  # hover height above a target before descending
# Release with the tip this far above the object's resting height (a 24 mm cube: tip at 15 mm on the table,
# 19 mm on the 4 mm tray floor); higher drops make objects tumble.
RELEASE_GAP = 0.003

# Cell rules (multi-arm scenes only; single-arm scenes keep the old motions so their episode logs replay). The jaws
# close along the base -> target line and the fixed jaw sits ~20 mm base-side of the tip site: with the tip on the
# centre of a 34 mm block it cleared the block by 3 mm and stalled (Hanoi 34/28/22 with a centred grasp: 0 / 10). The
# grasp point shifts along that line so both jaws clear the block by JAW_CLEAR_M (jaw gap = width + 16 mm); for the
# 24 mm cube the shift is zero. Items are carried 2 cm over the tallest thing on the table (probe hard1/hanoi.py,
# "low hover": 4 blocks 10 / 10), never lower than the old approach height, and as high as reachable at most.
FIXED_JAW_M = 0.020
JAW_CLEAR_M = 0.008
CARRY_CLEAR_M = 0.02
# Stacking (docs/multi-arm-plan.md): carry the object over a stack at min(stack top + 0.094, 0.138). The fixed
# 0.082 hover failed level 4 in 10 / 10 (the carried cube swept the stack); adaptive: 2-5 cubes 10 / 10, lean <= 1.1 deg.
# 0.138 is just under the highest top-down tip (0.142).
STACK_HOVER_ABOVE_M = 0.094
MAX_HOVER_Z = 0.138


def _hover_steps(sim: TabletopSim, arm: Arm, x: float, y: float, hovers: list[float]) -> Steps:
    """Move over (x, y) at the first reachable hover height in `hovers` (highest first); returns it."""
    for i, z in enumerate(hovers):
        try:  # IK runs before the first step: an unreachable height has moved nothing
            yield from sim.move_to_steps(arm, x, y, z)
            return z
        except SkillError as e:
            if e.code != "unreachable" or i == len(hovers) - 1:
                raise
    raise AssertionError("no hover heights")


def _hovers(high: float, low: float) -> list[float]:
    """Candidate carry heights from `high` (at most MAX_HOVER_Z) down to `low`, 6 mm apart."""
    top = min(high, MAX_HOVER_Z)
    n = max(int((top - low) / 0.006), 0)
    return [top - 0.006 * i for i in range(n + 1)]


def _clear_hover(sim: TabletopSim, carried: str | None, carried_half_h: float) -> float:
    """Tip height that carries an object (half-height `carried_half_h`) CARRY_CLEAR_M over everything perception
    sees on the table, other than the object itself and whatever a gripper holds."""
    tips = [sim.tip_position(a) for a in sim.arms.values()]
    tallest = 0.0
    for n, p in sim.detect().items():
        if n == carried or any(np.linalg.norm(p - t) < 0.03 for t in tips):
            continue
        tallest = max(tallest, float(p[2]) + sim.half_height(n))
    return tallest + carried_half_h + CARRY_CLEAR_M


def _grasp_point(sim: TabletopSim, arm: Arm, name: str, x: float, y: float) -> tuple[float, float]:
    """Tip target for a top-down grasp: shifted along the base -> object line so the fixed jaw clears the object
    by JAW_CLEAR_M (no shift for the 24 mm cube)."""
    off = FIXED_JAW_M - JAW_CLEAR_M - sim.extent(name)[0]
    if abs(off) < 0.0005:
        return x, y
    r = arm.radial(np.array([x, y, 0.0]))
    return x + off * float(r[0]), y + off * float(r[1])


def pick(sim: TabletopSim, arm: Arm, name: str) -> Steps:
    """Top-down grasp of `name` where perception sees it, and lift."""
    state = sim.perceived_state(name)
    if sim.gripper_holding(arm):
        raise SkillError("gripper is already holding an object; place it first", "already_holding")
    x, y, z = state.position
    arm.touch_ok = name
    hovers = [z + APPROACH_HEIGHT]
    if sim.cell_rules:
        x, y = _grasp_point(sim, arm, name, x, y)
        clear = _clear_hover(sim, name, sim.half_height(name))
        hovers = _hovers(max(z + APPROACH_HEIGHT, clear), max(z + 0.04, clear))
    yield from sim.set_gripper_steps(arm, True, opening=sim.pre_grasp_opening(name))
    hover = yield from _hover_steps(sim, arm, x, y, hovers)
    yield from sim.move_to_steps(arm, x, y, z + 0.002, duration=0.8)
    yield from sim.set_gripper_steps(arm, False)
    yield from sim.move_to_steps(arm, x, y, hover, duration=0.8)
    if not sim.gripper_holding(arm):
        raise SkillError(f"grasp missed: the gripper closed fully at {name}'s position, nothing is held",
                         "grasp_missed")
    return True


def place(sim: TabletopSim, arm: Arm, x: float, y: float, support_z: float = 0.0,
          hover_z: float | None = None) -> Steps:
    """Carry the held object over (x, y) at `hover_z` (default: approach height over a table cube; in the cell
    also clear of the tallest thing around), set it down on a surface at `support_z`, release, and rise back."""
    if not sim.gripper_holding(arm):
        raise SkillError("place needs an object in the gripper; pick one first", "not_holding")
    hovers = [0.012 + APPROACH_HEIGHT if hover_z is None else hover_z]
    if sim.cell_rules and hover_z is None:
        held = sim.held_object(arm)
        clear = _clear_hover(sim, held, sim.half_height(held) if held else 0.012)
        hovers = _hovers(max(hovers[0], clear), max(0.07, clear))
    yield from _set_down(sim, arm, x, y, support_z, hovers)


def _set_down(sim: TabletopSim, arm: Arm, x: float, y: float, support_z: float, hovers: list[float]) -> Steps:
    if not sim.gripper_holding(arm):
        raise SkillError("place needs an object in the gripper; pick one first", "not_holding")
    held = sim.held_object(arm)
    arm.touch_ok = held
    hover = yield from _hover_steps(sim, arm, x, y, hovers)
    if not sim.gripper_holding(arm):
        # Proprioception again: the jaw closed past the holding angle on the way, so the object slipped out.
        # Measuring the offset on it anyway aimed a placement 578 mm away (a soap flung across the table).
        raise SkillError("dropped: the object slipped out of the gripper on the way to the target", "dropped")
    if held:
        # Aim the object, not the tip: the cube sits off-centre in the grip, and the offset turns
        # with the wrist (5-DOF: yaw follows the base pan), so measure it here above the target.
        off = sim.data.xpos[sim.model.body(held).id][:2] - sim.tip_position(arm)[:2]
        if np.hypot(*off) > 0.03:  # a held item is within ~3 cm of the tip; anything else is not in the grip
            off = np.zeros(2)
        x, y = x - float(off[0]), y - float(off[1])
        yield from sim.move_to_steps(arm, x, y, hover, duration=0.4)
    release_z = support_z + (sim.half_height(held) if held else 0.012) + RELEASE_GAP
    try:
        # touching down is the point: stay there
        yield from sim.move_to_steps(arm, x, y, release_z, duration=0.8, retract=False)
    except SkillError as e:
        # Guarded descent: the object can sit lower in the grip than planned (a 40 g can slides 11 mm
        # while lifted), so stalling on the way down means it touched down. Release there.
        if e.code != "blocked":
            raise
    # Open just enough to let go: a full swing of the moving jaw knocks over neighbouring cubes. In the cell a block
    # wider than the cube gets 8 mm more than its width (probe hard1/hlib.py place_blk).
    release = GRIPPER_RELEASE
    if sim.cell_rules and held:
        release = max(GRIPPER_RELEASE, sim.jaw_opening(2 * sim.extent(held)[0] - 0.008))
    yield from sim.set_gripper_steps(arm, True, opening=release)
    yield from sim.move_to_steps(arm, x, y, hover, duration=0.6)
    if held is None:
        return
    # The scenario's scripted disturbances (a slip, an item sliding back) are the world's, not the motion's.
    yield from sim.after_place_steps(held, arm)


def place_in_tray(sim: TabletopSim, arm: Arm, tray: str | None = None) -> Steps:
    """Place the held object in the free slot of `tray` (default: the scene's tray) farthest from the items
    already there.

    Cubes collide, so each needs its own spot; earlier cubes drift a few mm, hence "farthest".
    """
    c = sim.containers.get(tray or sim.tray_name)
    if c is None:
        raise SkillError(f"unknown tray {tray!r}, trays: {sorted(sim.containers)}", "unknown_object")
    pos = sim.data.xpos[c.body]
    seen = sim.observe()["objects"]
    # the held object is lifted, never in a tray
    taken = [o["position"] for o in seen if o["in_tray"] and o.get("container", c.name) == c.name]
    slots = [(float(pos[0] + fx * c.half), float(pos[1] + fy * c.half)) for fx, fy in TRAY_SLOTS]
    clearance = [min((np.hypot(x - p[0], y - p[1]) for p in taken), default=1.0) for x, y in slots]
    best = int(np.argmax(clearance))
    if clearance[best] < 0.03:
        raise SkillError("tray is full", "tray_full")
    held = sim.held_object(arm)
    yield from place(sim, arm, *slots[best], support_z=c.floor_z)
    if held and sim.object_state(held).in_tray:
        sim.note_packed(held)


def place_on(sim: TabletopSim, arm: Arm, name: str) -> Steps:
    """Set the held object down on top of `name` (an item, or the top of a stack), aimed at where perception
    sees it, carried over at the adaptive stacking hover."""
    if not sim.gripper_holding(arm):
        raise SkillError("place_on needs an object in the gripper; pick one first", "not_holding")
    target = sim.perceived_state(name)
    if np.linalg.norm(np.subtract(target.position, sim.tip_position(arm))) < 0.03:
        raise SkillError(f"{name} is the object in the gripper; place it on something else", "invalid_target")
    x, y, z = target.position
    top = z + sim.half_height(name)
    hovers = [min(top + STACK_HOVER_ABOVE_M, MAX_HOVER_Z)]
    if sim.cell_rules:
        held = sim.held_object(arm)
        clear = _clear_hover(sim, held, sim.half_height(held) if held else 0.012)
        hovers = _hovers(max(hovers[0], clear), max(0.07, clear))
    yield from _set_down(sim, arm, x, y, top, hovers)
