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


LAYOUTS: dict[str, Callable[[random.Random], Layout]] = {
    "cell_weights": weights_layout, "cell_rake": rake_layout, "cell_drawer": drawer_layout,
    "cell_hanoi": hanoi_layout, "cell_bin": bin_layout, "cell_restock": restock_layout}


def scene_layout(scene: str, seed: int) -> Layout | None:
    """The seeded layout for a scene registered here, or None."""
    make = LAYOUTS.get(scene)
    return make(random.Random(seed)) if make else None
