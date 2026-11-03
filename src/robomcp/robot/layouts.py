"""Seeded layouts for the two-arm task scenes: pure functions of a `random.Random`, each returning a layout for
`TabletopSim.reset` (object → (x, y, yaw) or (x, y, yaw, support_z)). The ranges come from the probes that showed
the scripted policy works across them (docs/multi-arm-plan.md; tests/test_hard_tasks.py runs them per seed).

    layout = scene_layout("cell_drawer", seed)   # None for scenes without one here
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

Layout = dict[str, tuple[float, ...]]

# Weights: each arm's private region, on the side away from its own tote (tote_a at (0.11, -0.18), tote_b at
# (0.44, 0.18)); 0.17-0.33 m from that arm's base, in its ring but closer than the 0.25 m weighing radius at the near
# end, so weighing where it was picked does not always work.
WEIGHT_CUBES = ("cube_1", "cube_2", "cube_3", "cube_4")
A_ITEMS = ((0.12, 0.20), (0.12, 0.26))  # x range, y range
B_ITEMS = ((0.35, 0.43), (-0.26, -0.12))
ITEM_GAP_M = 0.06  # staging-spot spacing that left neighbours untouched (13 / 13, 0 mm)

# Rake: the probe's range (scratchpad hard2/b_rake.py): 15 / 15 picked after raking at 0.37-0.42 m, 45-60 deg.
RAKE_R = (0.37, 0.42)
RAKE_BEARING_DEG = (45.0, 60.0)

# Drawer (cell_drawer.xml): closed, the front wall's outer face is at y 0.03, the bottom's top at z 0.005. The probe
# picked the cube at 3.5-5 cm behind the front wall (lateral offset 0). With the arm contact monitor: 3.5 cm deep, B's
# moving jaw brushes A's forearm (A holds the handle 7 cm further out) at 12-45 N, once blocked, worse the further
# toward A it sits; from 4 cm deep, 32 / 32 clean at lateral offsets -4..+10 mm.
DRAWER_FRONT_Y = 0.03
DRAWER_BOTTOM_Z = 0.005
DRAWER_DEPTH = (0.04, 0.05)
DRAWER_SIDEWAYS = (-0.004, 0.008)  # + is toward B
# The red distractor: A's region, clear of the cabinet (x 0.218-0.342, y -0.08-0.025) and the tote.
DRAWER_RED = ((0.12, 0.18), (-0.20, -0.10))


def _spread(rng: random.Random, n: int, xr: tuple[float, float], yr: tuple[float, float],
            taken: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    while len(out) < n:
        p = (rng.uniform(*xr), rng.uniform(*yr))
        if all(math.dist(p, q) > ITEM_GAP_M for q in [*taken, *out]):
            out.append(p)
    return out


def weights_layout(rng: random.Random) -> Layout:
    """Two cubes in each arm's region; which cube (heavy or light) starts where is shuffled."""
    spots = _spread(rng, 2, *A_ITEMS, []) + _spread(rng, 2, *B_ITEMS, [])
    names = list(WEIGHT_CUBES)
    rng.shuffle(names)
    return {n: (x, y, rng.uniform(-0.4, 0.4)) for n, (x, y) in zip(names, spots)}


def rake_layout(rng: random.Random) -> Layout:
    """The blue cube out of both arms' reach, where A can rake it in."""
    r, th = rng.uniform(*RAKE_R), math.radians(rng.uniform(*RAKE_BEARING_DEG))
    return {"blue_cube": (r * math.cos(th), r * math.sin(th), rng.uniform(-math.pi, math.pi))}


def drawer_layout(rng: random.Random) -> Layout:
    """The blue cube somewhere inside the closed drawer; the red one in A's region."""
    depth = rng.uniform(*DRAWER_DEPTH)
    (x0, x1), (y0, y1) = DRAWER_RED
    return {"blue_cube": (0.28 + rng.uniform(*DRAWER_SIDEWAYS), DRAWER_FRONT_Y - depth,
                          rng.uniform(-0.15, 0.15), DRAWER_BOTTOM_Z),
            "red_cube": (rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi))}


# Hanoi (cell_hanoi.xml, probe hard1/hanoi.py): the stack on A's peg, each block jittered +-3 mm and turned square to
# A's jaws +-10 deg, 0.5 mm apart; largest first. 10 / 10 solved over that jitter.
HANOI_BLOCKS = (("blue_block", 0.034), ("green_block", 0.028), ("orange_block", 0.022))
PEG_A, PEG_LENS, PEG_B, RELAY_SPOT = (0.12, 0.17), (0.245, 0.0), (0.43, -0.17), (0.305, 0.0)


def hanoi_layout(rng: random.Random) -> Layout:
    """The three blocks stacked on A's peg, largest at the bottom."""
    square = math.atan2(PEG_A[1], PEG_A[0])
    layout, z = {}, 0.0
    for name, size in HANOI_BLOCKS:
        layout[name] = (PEG_A[0] + rng.uniform(-0.003, 0.003), PEG_A[1] + rng.uniform(-0.003, 0.003),
                        square + math.radians(rng.uniform(-10, 10)), z + 0.0005)
        z += size + 0.0005
    return layout


# Deep bin (cell_bin.xml, probe hard1/bin.py): the channel at A's peg spot, along A's reach; the cubes stacked in it,
# each +-3 mm along and across the channel (it leaves 4 mm a side), square to it, 0.5 mm apart. Bottom first.
BIN_XY = (0.12, 0.17)
BIN_CUBES = ("blue_cube", "green_cube", "red_cube")


def bin_layout(rng: random.Random) -> Layout:
    """The three cubes stacked in the channel, blue at the bottom."""
    yaw = math.atan2(BIN_XY[1], BIN_XY[0])
    c, s = math.cos(yaw), math.sin(yaw)
    layout = {}
    for k, name in enumerate(BIN_CUBES):
        along, across = rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003)
        layout[name] = (BIN_XY[0] + along * c - across * s, BIN_XY[1] + along * s + across * c, yaw,
                        k * 0.0245 + 0.0003)
    return layout


# Restock (cell_restock.xml): the drawer cube as in drawer_layout; the cup over the red cube in A's region, square to
# A and 0.2 m or more out (clutter: at 16 cm the wrist met the cup 2 / 3); one look-alike cube in each arm's region on
# the +y side (which one is heavy is shuffled); the soap in B's region. Totes and the drawer stay where the model has
# them; the -y side and the lens are left free for staging.
RESTOCK_CUP = ((0.13, 0.17), (0.16, 0.22))
RESTOCK_A = ((0.12, 0.20), (0.06, 0.26))
RESTOCK_B = ((0.35, 0.43), (0.12, 0.26))


def restock_layout(rng: random.Random) -> Layout:
    """Drawer cube, covered red cube, a heavy and a light look-alike (one per arm), the soap."""
    layout = {"blue_cube": drawer_layout(rng)["blue_cube"]}
    x, y = rng.uniform(*RESTOCK_CUP[0]), rng.uniform(*RESTOCK_CUP[1])
    square = math.atan2(y, x) + rng.uniform(-0.15, 0.15)
    layout["red_cube"] = layout["cyan_cup"] = (x, y, square)
    (a,) = _spread(rng, 1, *RESTOCK_A, [(x, y)])
    b, soap = _spread(rng, 2, *RESTOCK_B, [])
    names = ["cube_1", "cube_2"]
    rng.shuffle(names)
    layout[names[0]], layout[names[1]] = (*a, rng.uniform(-0.4, 0.4)), (*b, rng.uniform(-0.4, 0.4))
    layout["yellow_soap"] = (*soap, rng.uniform(-math.pi, math.pi))
    return layout


# ------------------------------------------- collaboration scenarios (relay, tower, two orders, contested tray)
# Regions by reach: arm a at (0, 0) facing +x, b at (0.55, 0) facing -x, each reaching a ring 0.12-0.35 m (+-102 deg).
# A *private* region is 0.17-0.31 m from its own arm within +-65 deg of its facing (at 76 deg the IK from the
# look pose missed by 171 mm) and >= 0.40 m from the other arm
# (margin on both sides of the ring edge; at 0.143 m the hover above a cube was 4.4 mm out of IK reach); the *lens* is
# 0.17-0.32 m from both.
ARM_BASES = {"a": (0.0, 0.0), "b": (0.55, 0.0)}
ARM_FACING = {"a": 0.0, "b": math.pi}
OWN_R, OTHER_MIN_R, MAX_BEARING = (0.17, 0.31), 0.40, math.radians(65)
TOTE_RELAY = (0.44, 0.18)  # cell.xml: the 14 cm tote in B's region
ORDER_TOTES = {"tote_a": (0.11, -0.18), "tote_b": (0.44, 0.18)}  # cell_orders.xml
TOTE_CLEAR_M = 0.11  # item centre from a tote centre: outside the 14 cm tote with a jaw's width to spare
BUILD_SPOT = (0.275, 0.0)  # cell_tower.xml's mark, cell_contested.xml's 9 cm tray
BUILD_CLEAR_M = 0.08
# Relay staging spots in the middle of the lens, 12 cm apart across the base-base line: A stages the next cube on one
# while B picks from the other (>= 8 cm between arms in the lens). x 0.275 is inside the safety gate (x <= 0.33 m in
# each arm's frame); the grid's x 0.215 / 0.335 spots are not, for one arm or the other.
RELAY_SPOTS = ((0.275, 0.06), (0.275, -0.06))
# Two orders: each arm stages a crossing item on its own side of the midline, 12 cm apart (tests/test_hard_tasks.py
# SPOT); the can and the soap stand clear of both (an arm picking at a spot knocked a can 3.5 cm away).
ORDER_HANDOVER = {"a": (0.245, 0.052), "b": (0.305, -0.052)}
HANDOVER_CLEAR_M = 0.07


def _from(arm: str, p: tuple[float, ...]) -> tuple[float, float]:
    """Distance and bearing (rad, 0..pi from the arm's facing) of p from an arm's base."""
    bx, by = ARM_BASES[arm]
    d = math.atan2(p[1] - by, p[0] - bx) - ARM_FACING[arm]
    return math.dist(p[:2], (bx, by)), abs(math.atan2(math.sin(d), math.cos(d)))


def private(arm: str, p: tuple[float, ...]) -> bool:
    r, bearing = _from(arm, p)
    return OWN_R[0] <= r <= OWN_R[1] and bearing <= MAX_BEARING and _from("b" if arm == "a" else "a", p)[0] >= OTHER_MIN_R


def in_lens(p: tuple[float, ...]) -> bool:
    return all(OWN_R[0] <= _from(k, p)[0] <= 0.32 for k in ARM_BASES)


def _region(rng: random.Random, ok: Callable[[tuple[float, float]], bool], taken: list[tuple[float, float]],
            avoid: list[tuple[tuple[float, float], float]]) -> tuple[float, float]:
    """A point where `ok` holds, ITEM_GAP_M from `taken`, clear of each (centre, radius) in `avoid`. Bounded."""
    for _ in range(10_000):
        p = (rng.uniform(0.0, 0.55), rng.uniform(-0.31, 0.31))
        if ok(p) and all(math.dist(p, q) > ITEM_GAP_M for q in taken) and all(math.dist(p, c) > r for c, r in avoid):
            taken.append(p)
            return p
    raise RuntimeError("no free spot for an item: the region is too crowded")


def _scatter(rng: random.Random, plan: list[tuple[str, Callable[[tuple[float, float]], bool]]],
             avoid: list[tuple[tuple[float, float], float]]) -> Layout:
    taken: list[tuple[float, float]] = []
    return {name: (*_region(rng, ok, taken, avoid), rng.uniform(-math.pi, math.pi)) for name, ok in plan}


def _side(arm: str) -> Callable[[tuple[float, float]], bool]:
    return lambda p: private(arm, p)


def relay_layout(rng: random.Random) -> Layout:
    """Relay: the three cubes in A's private region, clear of B's tote."""
    return _scatter(rng, [(n, _side("a")) for n in ("red_cube", "green_cube", "blue_cube")],
                    [(TOTE_RELAY, TOTE_CLEAR_M)])


def tower_layout(rng: random.Random) -> Layout:
    """Tower / contested tray: red and green on A's side, blue and yellow on B's; the middle of the lens clear."""
    return _scatter(rng, [("red_cube", _side("a")), ("green_cube", _side("a")), ("blue_cube", _side("b")),
                          ("yellow_cube", _side("b"))], [(BUILD_SPOT, BUILD_CLEAR_M)])


def orders_layout(rng: random.Random) -> Layout:
    """Two orders: tote_a takes red, blue and the can; tote_b green and yellow (and the soap, which nobody can pick).
    Red starts on B's side and green on A's, so both cross the table; the can and the soap stand in the lens; the cup
    (A's side) is a distractor."""
    plan = [("red_cube", _side("b")), ("yellow_cube", _side("b")),
            ("green_cube", _side("a")), ("blue_cube", _side("a")), ("cyan_cup", _side("a")),
            ("orange_can", in_lens), ("yellow_soap", in_lens)]
    return _scatter(rng, plan, [(c, TOTE_CLEAR_M) for c in ORDER_TOTES.values()]
                    + [(p, HANDOVER_CLEAR_M) for p in ORDER_HANDOVER.values()])


LAYOUTS: dict[str, Callable[[random.Random], Layout]] = {
    "cell_weights": weights_layout, "cell_rake": rake_layout, "cell_drawer": drawer_layout,
    "cell_hanoi": hanoi_layout, "cell_bin": bin_layout, "cell_restock": restock_layout,
    "cell": relay_layout, "cell_tower": tower_layout, "cell_orders": orders_layout, "cell_contested": tower_layout}


def scene_layout(scene: str, seed: int) -> Layout | None:
    """The seeded layout for a scene registered here, or None."""
    make = LAYOUTS.get(scene)
    return make(random.Random(seed)) if make else None


# ------------------------------------------------------------------ single-arm scenes (moved from the server)

def tabletop_layout(rng: random.Random, objects: list[str]) -> Layout:
    """Tabletop: every object somewhere in front of the arm, 5 cm apart."""
    layout: Layout = {}
    taken: list[tuple[float, float]] = []
    for name in objects:
        while True:
            x, y = rng.uniform(0.15, 0.27), rng.uniform(-0.12, 0.10)
            if all((x - a) ** 2 + (y - b) ** 2 > 0.05**2 for a, b in taken):
                break
        taken.append((x, y))
        layout[name] = (x, y)
    return layout


def kitting_layout(rng: random.Random, objects: list[str]) -> Layout:
    """Kitting: every item somewhere in front of the arm, 4.5 cm apart (closer than the 10 cm open jaws, so
    neighbours can get in the way), each turned by a random yaw."""
    layout: Layout = {}
    for name in objects:
        while True:
            x, y = rng.uniform(0.15, 0.28), rng.uniform(-0.13, 0.10)
            if all((x - a) ** 2 + (y - b) ** 2 > 0.045**2 for a, b, _ in layout.values()):
                break
        layout[name] = (x, y, rng.uniform(-math.pi, math.pi))
    return layout


# Clutter scene (scripts/probe_clutter.py): the jaws close across the base → object direction, so the square cup
# stands turned square to the arm (a 1 rad turn put its 4.5 cm diagonal between the jaws and the arm stalled), and
# covered items sit 19 cm or more out (at 16 cm the wrist met the cup in 2 of 3 trials).
SQUARE_TO_ARM = {"cyan_cup"}
BEHIND_M = 0.035  # a box this far behind an item (away from the base) stalls the descending jaw: 6 / 6 blocked


def clutter_layout(rng: random.Random, objects: list[str], setup: dict) -> Layout:
    """Clutter: `setup.cover` {cover: item} puts the cover over the item; `setup.block` {obstacle: item} stands the
    obstacle just behind the item, where the opening jaw comes down. Everything else is scattered 4.5 cm apart."""
    layout: Layout = {}

    def square(x: float, y: float) -> float:
        return math.atan2(y, x) + rng.uniform(-0.15, 0.15)

    def free(x: float, y: float, gap: float = 0.045) -> bool:
        return all(math.hypot(x - a, y - b) > gap for a, b, _ in layout.values())

    for cover, item in setup.get("cover", {}).items():
        while not free(x := rng.uniform(0.19, 0.26), y := rng.uniform(-0.10, 0.07), 0.06):
            pass
        layout[item] = layout[cover] = (x, y, square(x, y))
    for obstacle, item in setup.get("block", {}).items():
        while True:
            x, y = rng.uniform(0.17, 0.24), rng.uniform(-0.10, 0.07)
            a = math.atan2(y, x)
            bx, by = x + BEHIND_M * math.cos(a), y + BEHIND_M * math.sin(a)
            if free(x, y, 0.06) and free(bx, by, 0.06):
                break
        layout[item], layout[obstacle] = (x, y, a), (bx, by, a)
    # 6 cm clear around the scenario's items: a scattered neighbour at 4.5 cm blocked the uncovered cube (seed 4),
    # a second obstruction the task did not set up.
    staged = [layout[n][:2] for n in layout]
    for name in objects:
        if name in layout or name in setup.get("in_tray", []):
            continue
        while not (free(x := rng.uniform(0.15, 0.28), y := rng.uniform(-0.13, 0.10))
                   and all(math.hypot(x - a, y - b) > 0.06 for a, b in staged)):
            pass
        layout[name] = (x, y, square(x, y) if name in SQUARE_TO_ARM else rng.uniform(-math.pi, math.pi))
    return layout


def reset_layout(scene: str, seed: int | None, objects: list[str], setup: dict) -> Layout | None:
    """The layout reset_scene uses: None without a seed (model positions), else the scene's seeded layout."""
    if seed is None:
        return None
    if scene == "kitting":
        return kitting_layout(random.Random(seed), objects)
    if scene == "clutter":
        return clutter_layout(random.Random(seed), objects, setup)
    if (cell := scene_layout(scene, seed)) is not None:
        return cell  # the two-arm task scenes: ranges the scripted policies were probed over
    return tabletop_layout(random.Random(seed), objects)
