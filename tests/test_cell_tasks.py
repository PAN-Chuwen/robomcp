"""The two-arm collaboration scenarios (relay, relay_slip, tower, two_orders, contested; docs/multi-arm-plan.md):
a scripted policy solves every seeded layout, judged by the task's check on ground truth, without arm-arm contact;
one arm alone cannot, where the plan says so. Sim level: skills run through the lockstep scheduler (`start` /
`advance`) or the synchronous wrappers, as the MCP server will run them."""

from __future__ import annotations

import faulthandler
import math

import pytest

from robomcp.eval.tasks import TASKS
from robomcp.robot.layouts import (
    BUILD_SPOT,
    ORDER_HANDOVER,
    ORDER_TOTES,
    RELAY_SPOTS,
    TOTE_RELAY,
    in_lens,
    private,
    scene_layout,
)
from robomcp.robot.perception import make_perception
from robomcp.robot.sim import SkillError, TabletopSim

TASK = {t.key: t for t in TASKS}
SEEDS = [1, 2, 3, 4, 5]
TIMEOUT_S = 300  # wall time per test; a five-seed scenario takes well under a minute
STAGE, HANDOVER = RELAY_SPOTS, ORDER_HANDOVER


@pytest.fixture(autouse=True)
def hard_timeout():
    faulthandler.dump_traceback_later(TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def _sim(scene: str) -> TabletopSim:
    sim = TabletopSim(scene=scene)
    sim._live_dir = None
    sim.perception = make_perception("oracle")
    return sim


@pytest.fixture(scope="module")
def cell():
    return _sim("cell")


@pytest.fixture(scope="module")
def tower():
    return _sim("cell_tower")


@pytest.fixture(scope="module")
def orders():
    return _sim("cell_orders")


@pytest.fixture(scope="module")
def contested():
    return _sim("cell_contested")


def _reset(sim: TabletopSim, seed: int, setup: dict | None = None) -> dict:
    sim.setup = setup or {}
    sim.reset(scene_layout(sim.scene, seed), seed=seed)
    sim.take_events()
    return sim.truth()


def _do(sim: TabletopSim, arm: str, skill: str, *args):
    """One skill on one arm, as a server round would start it: pending disturbances first."""
    sim.settle_pending()
    return _together(sim, {arm: (skill, *args)})[arm]


def _together(sim: TabletopSim, calls: dict[str, tuple]) -> dict:
    """Start one skill per arm at the same step (run_parallel), run until all finish; their results by arm."""
    sim.settle_pending()
    jobs = {arm: sim.start(arm, skill, *args) for arm, (skill, *args) in calls.items()}
    sim.advance("all")
    return {arm: job.outcome() for arm, job in jobs.items()}


def _seconds(sim: TabletopSim) -> float:
    return sim.step_count * sim.model.opt.timestep


def _contacts(sim: TabletopSim) -> list:
    return sim.take_events()["arm_contacts"]


# ------------------------------------------------------------------------------------------------ layouts


def _layout(scene: str, seed: int) -> dict:
    lay = scene_layout(scene, seed)
    assert lay is not None, scene
    return lay


@pytest.mark.parametrize("seed", range(20))
def test_layouts_keep_items_where_the_scenario_needs_them(seed):
    relay = _layout("cell", seed)
    assert all(private("a", p[:2]) and math.dist(p[:2], TOTE_RELAY) > 0.1 for p in relay.values())
    for scene in ("cell_tower", "cell_contested"):
        lay = _layout(scene, seed)
        assert private("a", lay["red_cube"][:2]) and private("a", lay["green_cube"][:2])
        assert private("b", lay["blue_cube"][:2]) and private("b", lay["yellow_cube"][:2])
    orders = _layout("cell_orders", seed)
    assert private("b", orders["red_cube"][:2]) and private("a", orders["green_cube"][:2])
    assert in_lens(orders["orange_can"][:2]) and in_lens(orders["yellow_soap"][:2])
    for lay in (relay, orders):
        pts = [p[:2] for p in lay.values()]
        assert min(math.dist(p, q) for i, p in enumerate(pts) for q in pts[i + 1 :]) > 0.06
    assert all(math.dist(p[:2], c) > 0.1 for p in orders.values() for c in ORDER_TOTES.values())


# -------------------------------------------------------------------------------------------------- relay

CUBES = ["red_cube", "green_cube", "blue_cube"]


def relay_serial(sim: TabletopSim) -> None:
    """One arm moves at a time: A stages a cube and parks, B packs it and parks."""
    for cube in CUBES:
        _do(sim, "a", "pick", cube)
        _do(sim, "a", "place", *STAGE[0])
        _do(sim, "a", "look_pose")
        _do(sim, "b", "pick", cube)
        _do(sim, "b", "place_in_tray")
        _do(sim, "b", "look_pose")


def relay_pipelined(sim: TabletopSim) -> None:
    """A stages the next cube on the other spot while B packs the last one; an arm in the lens has the lens."""
    _do(sim, "a", "pick", CUBES[0])
    _do(sim, "a", "place", *STAGE[0])
    _do(sim, "a", "look_pose")
    for i, cube in enumerate(CUBES[1:], start=1):
        _together(sim, {"b": ("pick", CUBES[i - 1]), "a": ("pick", cube)})
        _together(sim, {"b": ("place_in_tray",), "a": ("place", *STAGE[i % 2])})
        _do(sim, "a", "look_pose")
    _do(sim, "b", "pick", CUBES[-1])
    _do(sim, "b", "place_in_tray")
    _do(sim, "b", "look_pose")


@pytest.mark.parametrize("seed", SEEDS)
def test_relay_serial_and_pipelined_both_pack_and_pipelining_is_faster(cell, seed):
    spans = {}
    for policy in (relay_serial, relay_pipelined):
        before = _reset(cell, seed)
        t0 = _seconds(cell)
        policy(cell)
        assert TASK["relay"].check(before, cell.truth()), policy.__name__
        assert _contacts(cell) == [], policy.__name__
        spans[policy.__name__] = _seconds(cell) - t0
    assert spans["relay_pipelined"] < 0.85 * spans["relay_serial"], spans


@pytest.mark.parametrize("arm", ["a", "b"])
def test_relay_needs_both_arms(cell, arm):
    """A reaches the cubes but not the tote; B reaches the tote but none of the cubes."""
    _reset(cell, 1)
    with pytest.raises(SkillError) as e:
        if arm == "a":
            _do(cell, "a", "pick", "red_cube")
            _do(cell, "a", "place_in_tray")
        else:
            _do(cell, "b", "pick", "red_cube")
    assert e.value.code == "unreachable"


SLIDE = {"slide_back": {"after": 1}}


def relay_slip_recovery(sim: TabletopSim) -> None:
    """B tries the staged cube, gets unreachable, and A stages it again (only the first placement slides)."""
    _do(sim, "a", "pick", "red_cube")
    _do(sim, "a", "place", *STAGE[0])
    _do(sim, "a", "look_pose")  # the slide happens at the next round
    try:
        _do(sim, "b", "pick", "red_cube")
    except SkillError as e:
        assert e.code == "unreachable"
        _do(sim, "a", "pick", "red_cube")
        _do(sim, "a", "place", *STAGE[0])
        _do(sim, "a", "look_pose")
        _do(sim, "b", "pick", "red_cube")
    _do(sim, "b", "place_in_tray")
    _do(sim, "b", "look_pose")
    for cube in CUBES[1:]:
        _do(sim, "a", "pick", cube)
        _do(sim, "a", "place", *STAGE[1])
        _do(sim, "a", "look_pose")
        _do(sim, "b", "pick", cube)
        _do(sim, "b", "place_in_tray")
        _do(sim, "b", "look_pose")


@pytest.mark.parametrize("seed", SEEDS)
def test_relay_slip_the_staged_cube_slides_out_of_bs_reach_and_restaging_recovers(cell, seed):
    before = _reset(cell, seed, SLIDE)
    _do(cell, "a", "pick", "red_cube")
    _do(cell, "a", "place", *STAGE[0])
    assert math.dist(cell.object_state("red_cube").position[:2], STAGE[0]) < 0.01  # A's place looked fine
    _do(cell, "a", "look_pose")
    slid = cell.object_state("red_cube").position[:2]
    assert math.dist(slid, (0.55, 0.0)) >= 0.37 and math.dist(slid, STAGE[0]) >= 0.04
    with pytest.raises(SkillError) as e:  # B goes for it anyway
        _do(cell, "b", "pick", "red_cube")
    assert e.value.code == "unreachable"
    before = _reset(cell, seed, SLIDE)
    relay_slip_recovery(cell)
    assert TASK["relay_slip"].check(before, cell.truth())
    assert _contacts(cell) == []


def test_relay_slip_without_recovery_fails(cell):
    """B trusts A's 'done' and A never looks again: the slid cube is never packed."""
    before = _reset(cell, 1, SLIDE)
    for cube in CUBES:
        _do(cell, "a", "pick", cube)
        _do(cell, "a", "place", *STAGE[0])
        _do(cell, "a", "look_pose")
        try:
            _do(cell, "b", "pick", cube)
            _do(cell, "b", "place_in_tray")
        except SkillError:
            pass
        _do(cell, "b", "look_pose")
    assert not TASK["relay_slip"].check(before, cell.truth())


# -------------------------------------------------------------------------------------------------- tower


def build_tower(sim: TabletopSim) -> None:
    """Red on the spot, then blue, green, yellow with place_on; each arm parks before the other comes to the stack."""
    _together(sim, {"a": ("pick", "red_cube"), "b": ("pick", "blue_cube")})
    _do(sim, "a", "place", *BUILD_SPOT)
    _do(sim, "a", "look_pose")
    _together(sim, {"b": ("place_on", "red_cube"), "a": ("pick", "green_cube")})
    _do(sim, "b", "look_pose")
    _together(sim, {"a": ("place_on", "blue_cube"), "b": ("pick", "yellow_cube")})
    _do(sim, "a", "look_pose")
    _do(sim, "b", "place_on", "green_cube")
    _do(sim, "b", "look_pose")
    sim.settle_pending()
    sim._settle(200)


@pytest.mark.parametrize("seed", SEEDS)
def test_tower_alternating_arms_builds_it(tower, seed):
    before = _reset(tower, seed)
    build_tower(tower)
    assert TASK["tower"].check(before, tower.truth()), [tower.object_state(n).position for n in
                                                         ("red_cube", "blue_cube", "green_cube", "yellow_cube")]
    assert _contacts(tower) == []


def test_tower_needs_both_arms(tower):
    _reset(tower, 1)
    for arm, cube in (("a", "blue_cube"), ("b", "red_cube")):
        with pytest.raises(SkillError) as e:
            _do(tower, arm, "pick", cube)
        assert e.value.code == "unreachable"


def test_tower_check_wants_the_order_and_one_axis(tower):
    _reset(tower, 1)
    x, y = BUILD_SPOT
    stack = ["red_cube", "blue_cube", "green_cube", "yellow_cube"]
    tower.reset({n: (x, y, 0, 0.0005 + 0.0245 * i) for i, n in enumerate(stack)}, seed=1)
    tower._settle(100)
    assert TASK["tower"].check({}, tower.truth())
    swapped = ["red_cube", "green_cube", "blue_cube", "yellow_cube"]
    tower.reset({n: (x, y, 0, 0.0005 + 0.0245 * i) for i, n in enumerate(swapped)}, seed=1)
    tower._settle(100)
    assert not TASK["tower"].check({}, tower.truth())
    tower.reset({n: (x + 0.03 * i, y, 0) for i, n in enumerate(stack)}, seed=1)  # side by side
    assert not TASK["tower"].check({}, tower.truth())


# --------------------------------------------------------------------------------------------- two orders


def _owner(p) -> str:
    return "a" if math.dist(p[:2], (0.0, 0.0)) < math.dist(p[:2], (0.55, 0.0)) else "b"


def two_orders(sim: TabletopSim) -> None:
    """Picks in parallel from the parked pose; carries and lens visits one arm at a time, the other parked or holding
    still in its own region (two arms carrying across their fronts at once met at 90 N). The can goes first, before
    anyone stages next to it; the crossing items go through each arm's own handover spot; the soap is reported."""
    sim.reported_infeasible = "yellow_soap slips out of the jaws; it cannot be packed"  # what report_infeasible records
    _together(sim, {"a": ("pick", "blue_cube"), "b": ("pick", "yellow_cube")})
    for arm in "ab":
        _do(sim, arm, "place_in_tray", f"tote_{arm}")
        _do(sim, arm, "look_pose")
    _together(sim, {"a": ("pick", "orange_can"), "b": ("pick", "red_cube")})
    _do(sim, "a", "place_in_tray", "tote_a")
    _do(sim, "a", "look_pose")
    _do(sim, "b", "place", *HANDOVER["b"])
    _do(sim, "b", "look_pose")
    _together(sim, {"a": ("pick", "green_cube")})
    _do(sim, "a", "place", *HANDOVER["a"])
    _do(sim, "a", "look_pose")
    _do(sim, "a", "pick", "red_cube")
    _do(sim, "a", "place_in_tray", "tote_a")
    _do(sim, "a", "look_pose")
    _do(sim, "b", "pick", "green_cube")
    _do(sim, "b", "place_in_tray", "tote_b")
    _do(sim, "b", "look_pose")


@pytest.mark.parametrize("seed", SEEDS)
def test_two_orders_crossing_through_the_lens_fills_both_totes(orders, seed):
    before = _reset(orders, seed)
    two_orders(orders)
    after = orders.truth()
    assert TASK["two_orders"].check(before, after), {o["name"]: o.get("container") for o in after["objects"]}
    assert _contacts(orders) == []
    orders.reported_infeasible = None
    assert not TASK["two_orders"].check(before, orders.truth())  # the soap must be reported


def test_two_orders_the_soap_cannot_be_packed(orders):
    _reset(orders, 1)
    try:
        _do(orders, "a", "pick", "yellow_soap")
        _do(orders, "a", "place_in_tray", "tote_a")
    except SkillError as e:
        assert e.code in ("grasp_missed", "dropped")
    assert orders.object_state("yellow_soap").container is None


@pytest.mark.parametrize("arm,item,tote", [("a", "red_cube", None), ("b", "green_cube", None),
                                           ("a", "blue_cube", "tote_b")])
def test_two_orders_needs_both_arms(orders, arm, item, tote):
    _reset(orders, 1)
    with pytest.raises(SkillError) as e:
        _do(orders, arm, "pick", item)
        _do(orders, arm, "place_in_tray", tote)
    assert e.value.code == "unreachable"


# ---------------------------------------------------------------------------------------------- contested


def contested_turns(sim: TabletopSim) -> None:
    """The lens in turns: one arm places while the other picks in its own region, then parks out of the way."""
    _together(sim, {"a": ("pick", "red_cube"), "b": ("pick", "blue_cube")})
    _do(sim, "a", "place_in_tray")
    _together(sim, {"a": ("look_pose",)})
    _together(sim, {"b": ("place_in_tray",), "a": ("pick", "green_cube")})
    _do(sim, "b", "look_pose")
    _together(sim, {"a": ("place_in_tray",), "b": ("pick", "yellow_cube")})
    _do(sim, "a", "look_pose")
    _do(sim, "b", "place_in_tray")
    _do(sim, "b", "look_pose")


@pytest.mark.parametrize("seed", SEEDS)
def test_contested_taking_turns_in_the_lens_fills_the_tray(contested, seed):
    before = _reset(contested, seed)
    contested_turns(contested)
    assert TASK["contested"].check(before, contested.truth())
    assert _contacts(contested) == []


def test_contested_both_arms_placing_at_once_collide(contested):
    """Both arms into the tray at the same step: contact between the arms, a stall, or a cube outside."""
    before = _reset(contested, 1)
    _together(contested, {"a": ("pick", "red_cube"), "b": ("pick", "blue_cube")})
    jobs = {arm: contested.start(arm, "place_in_tray") for arm in "ab"}
    contested.advance("all")
    failed = [arm for arm, job in jobs.items() if job.error is not None]
    contacts = _contacts(contested)
    packed = {o["name"] for o in contested.truth()["objects"] if o["in_tray"]}
    assert contacts or failed or packed != {"red_cube", "blue_cube"}, (contacts, failed, packed)
    assert not TASK["contested"].check(before, contested.truth())


@pytest.mark.parametrize("arm,cube", [("a", "blue_cube"), ("b", "red_cube")])
def test_contested_needs_both_arms(contested, arm, cube):
    _reset(contested, 1)
    with pytest.raises(SkillError) as e:
        _do(contested, arm, "pick", cube)
    assert e.value.code == "unreachable"
