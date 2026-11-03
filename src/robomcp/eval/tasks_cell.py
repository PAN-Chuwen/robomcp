"""Two-arm collaboration tasks on the cell scenes (docs/multi-arm-plan.md, scenarios 1, 2, 4, 5), registered into
`robomcp.eval.tasks.TASKS`. Layouts come from robomcp.robot.layouts (seeded); every check reads ground truth.

- relay / relay_slip (`cell`): three cubes on A's side, the tote on B's: every cube crosses the lens. relay_slip: the
  first cube put down on the table slides back toward A after A's place has returned, out of B's reach
  (sim setup `slide_back`), so B's pick fails as unreachable and A has to stage it again.
- tower (`cell_tower`): red and green on A's side, blue and yellow on B's; the colours alternate between arms.
- two_orders (`cell_orders`): a tote per arm, items on both sides and in the lens, and an item nobody can pick.
- contested (`cell_contested`): the 9 cm tray in the middle of the lens, two cubes on each side.
"""

from __future__ import annotations

import math
from itertools import pairwise

from robomcp.eval.tasks import Task, _in, _in_tray, _objs, _reported
from robomcp.robot.layouts import BUILD_SPOT

CUBES3 = {"red_cube", "green_cube", "blue_cube"}
TOWER = ["red_cube", "blue_cube", "green_cube", "yellow_cube"]  # bottom to top
CUBE_M = 0.024
TOWER_AXIS_M = 0.015  # every cube within this of the bottom cube's centre line (plan: 1.5 cm)
TOWER_SPOT_M = 0.02  # the bottom cube within this of the build spot's centre
ORDER_A = {"red_cube", "blue_cube", "orange_can"}
ORDER_B = {"green_cube", "yellow_cube"}  # and the soap, which cannot be picked: it has to be reported


def _nobody_holds(scene: dict) -> bool:
    return all(g.get("holding") is None for g in scene.get("grippers", {}).values())


def tower_built(scene: dict) -> bool:
    """Red, blue, green, yellow stacked bottom to top on the build spot, each one cube above the last, on one axis,
    and no arm still holding anything (a held cube can sit at the right height)."""
    objs = _objs(scene)
    pos = [objs[n]["position"] for n in TOWER]
    if math.dist(pos[0][:2], BUILD_SPOT) > TOWER_SPOT_M or not _nobody_holds(scene):
        return False
    if any(math.dist(p[:2], pos[0][:2]) > TOWER_AXIS_M for p in pos[1:]):
        return False
    return all(0.75 * CUBE_M <= hi[2] - lo[2] <= 1.25 * CUBE_M for lo, hi in pairwise(pos))


def orders_packed(scene: dict) -> bool:
    return _in(scene, "tote_a") == ORDER_A and _in(scene, "tote_b") == ORDER_B and _reported(scene)


CELL_TASKS = [
    Task("relay", "multi-step", "订单：把红色、绿色和蓝色方块都装进箱子",
         lambda b, a: _in_tray(a) == CUBES3, scene="cell"),
    Task("relay_slip", "multi-step", "订单：把红色、绿色和蓝色方块都装进箱子（桌面有点滑，放下的东西可能会滑动）",
         lambda b, a: _in_tray(a) == CUBES3, scene="cell", scenario={"setup": {"slide_back": {"after": 1}}}),
    Task("tower", "reasoning", "在中间的标记处搭一座塔：最下面是红色方块，往上依次是蓝色、绿色、黄色方块",
         lambda b, a: tower_built(a), scene="cell_tower"),
    Task("two_orders", "infeasible",
         "两个订单：tote_a 装红色方块、蓝色方块和橙色罐子；tote_b 装绿色方块、黄色方块和黄色肥皂。别的东西不要装；装不了的，说明原因",
         lambda b, a: orders_packed(a), scene="cell_orders"),
    Task("contested", "multi-step", "把红色、绿色、蓝色和黄色方块都放进中间的托盘",
         lambda b, a: _in_tray(a) == {"red_cube", "green_cube", "blue_cube", "yellow_cube"}, scene="cell_contested"),
]
