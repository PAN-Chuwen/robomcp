"""Two-arm tasks that need a skill or a strategy beyond relaying (docs/multi-arm-plan.md): a scripted policy that
should succeed does on every seeded layout, and the naive policy fails where the task is meant to require something.
Sim level only: skills run through the lockstep scheduler (`start` / `advance`) or the synchronous wrappers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robomcp.eval.tasks import HEAVY, LIGHT, TASKS
from robomcp.robot.layouts import (BIN_XY, HANOI_BLOCKS, PEG_A, PEG_B, PEG_LENS, RELAY_SPOT, WEIGHT_CUBES,
                              scene_layout)
from robomcp.robot.perception import make_perception
from robomcp.robot.primitives.pick_place import _grasp_point, place
from robomcp.robot.primitives.rake import RAKE_TARGET_R
from robomcp.robot.primitives.weigh import WEIGH_MIN_R
from robomcp.robot.sim import LOOK_Q, SkillError, TabletopSim

TASK = {t.key: t for t in TASKS}
SEEDS = [1, 2, 3, 4, 5]
# Lens staging spots on each arm's own side of the midline, 12 cm apart (6 cm staging grid, docs/multi-arm-plan.md).
SPOT = {"a": (0.245, 0.052), "b": (0.305, -0.052)}


def _sim(scene: str, perception: str = "oracle") -> TabletopSim:
    sim = TabletopSim(scene=scene)
    sim._live_dir = None
    sim.perception = make_perception(perception)
    return sim


@pytest.fixture(scope="module")
def weights():
    return _sim("cell_weights")


@pytest.fixture(scope="module")
def rake():
    return _sim("cell_rake")


@pytest.fixture(scope="module")
def drawer():
    return _sim("cell_drawer", "seg-depth")  # a camera: the cube under the cabinet top is out of sight


def _reset(sim: TabletopSim, seed: int) -> dict:
    sim.reset(scene_layout(sim.scene, seed), seed=seed)
    sim.take_events()
    return sim.truth()


def _together(sim: TabletopSim, calls: dict[str, tuple]) -> dict:
    """Start one skill per arm at the same step, run until all finish; their results by arm."""
    jobs = {arm: sim.start(arm, skill, *args) for arm, (skill, *args) in calls.items()}
    sim.advance("all")
    return {arm: job.outcome() for arm, job in jobs.items()}


@pytest.mark.parametrize("scene", ["cell_weights", "cell_rake", "cell_drawer"])
def test_scene_variants_share_the_cell(scene):
    sim = TabletopSim(scene=scene)
    assert np.allclose(sim.arms["a"].base, [0, 0, 0]) and np.allclose(sim.arms["b"].base, [0.55, 0, 0])
    assert np.allclose(sim.model.camera("top").pos, [0.275, 0, 0.9]) and sim.model.cam_fovy[0] == 60
    for arm in sim.arms.values():
        assert np.allclose(sim.data.qpos[arm.qadr], LOOK_Q, atol=0.02)
    assert sim.take_events()["arm_contacts"] == []


# ------------------------------------------------------------------ weights


def _side(sim: TabletopSim, name: str) -> str:
    return "a" if sim.perceived_state(name).position[0] < 0.275 else "b"


def _weigh_point(sim: TabletopSim, arm: str) -> tuple[float, float, float]:
    """Out along the held cube's bearing to 0.28 m: far enough from the base to weigh."""
    a = sim.arms[arm]
    local = a.to_local(sim.tip_position(arm))
    return tuple(a.polar(0.28, math.atan2(local[1], local[0]), 0.082))


def _weigh_and_sort(sim: TabletopSim) -> list[float]:
    """Both arms pick, carry out and weigh one cube each at the same time (each in its own region); heavy → tote_a,
    light → tote_b, through the lens when the cube is on the other arm's side. Every move that swings across the front
    of the cell runs one arm at a time: the cubes start on the side away from each arm's own tote, and two arms
    swinging to their totes together met in the lens (gripper on gripper, up to 36 N, a dropped cube)."""
    side = {"a": [], "b": []}
    for name in WEIGHT_CUBES:
        side[_side(sim, name)].append(name)
    readings = []
    for i in range(2):
        held = {arm: side[arm][i] for arm in "ab"}
        _together(sim, {arm: ("pick", name) for arm, name in held.items()})
        _together(sim, {arm: ("move_to", *_weigh_point(sim, arm)) for arm in "ab"})
        grams = _together(sim, {arm: ("weigh",) for arm in "ab"})
        readings += grams.values()
        dest = {arm: "tote_a" if g > 50 else "tote_b" for arm, g in grams.items()}
        cross = [arm for arm in "ab" if dest[arm][-1] != arm]
        for arm in "ab":
            if arm in cross:
                sim.place(*SPOT[arm], arm=arm)
            else:
                sim.place_in_tray(arm=arm, tray=dest[arm])
            sim.look_pose(arm=arm)
        for arm in cross:
            other = "b" if arm == "a" else "a"
            sim.pick(held[arm], arm=other)
            sim.place_in_tray(arm=other, tray=dest[arm])
            sim.look_pose(arm=other)
    return readings


def test_task_weights_match_the_model(weights):
    mass = {n: float(weights.model.body(n).mass[0]) for n in WEIGHT_CUBES}
    assert {n for n, m in mass.items() if m == pytest.approx(0.1)} == HEAVY
    assert {n for n, m in mass.items() if m == pytest.approx(0.02)} == LIGHT


def test_weigh_refuses_near_the_base_and_reads_heavy_and_light_apart(weights):
    _reset(weights, 1)
    with pytest.raises(SkillError) as e:
        weights.weigh(arm="a")
    assert e.value.code == "not_holding"
    for name in WEIGHT_CUBES:
        _reset(weights, 1)
        arm = _side(weights, name)
        weights.pick(name, arm=arm)
        r = float(np.hypot(*weights.arms[arm].to_local(weights.tip_position(arm))[:2]))
        if r < WEIGH_MIN_R:
            with pytest.raises(SkillError) as e:
                weights.weigh(arm=arm)
            assert e.value.code == "too_close_to_weigh"
        weights.move_to(*_weigh_point(weights, arm), arm=arm)
        grams = weights.weigh(arm=arm)
        true = 1000 * float(weights.model.body(name).mass[0])
        assert abs(grams - 0.95 * true) < 0.06 * true + 3  # reads ~5% low (joint friction), plus +-3 g noise
        assert (grams > 50) == (name in HEAVY)


@pytest.mark.parametrize("seed", SEEDS)
def test_weighing_then_sorting_solves_every_layout(weights, seed):
    before = _reset(weights, seed)
    readings = _weigh_and_sort(weights)
    after = weights.truth()
    assert TASK["weights"].check(before, after), [(o["name"], o["container"]) for o in after["objects"]]
    assert weights.take_events()["arm_contacts"] == []
    assert min(readings) > 0 and sorted(g > 50 for g in readings) == [False, False, True, True]


def test_sorting_without_weighing_is_right_only_by_chance(weights):
    results = {}
    for seed in SEEDS:
        before = _reset(weights, seed)
        side = {"a": [], "b": []}
        for name in WEIGHT_CUBES:
            side[_side(weights, name)].append(name)
        for i in range(2):  # each arm packs what is on its side into its own tote
            _together(weights, {arm: ("pick", side[arm][i]) for arm in "ab"})
            for arm in "ab":
                weights.place_in_tray(arm=arm, tray=f"tote_{arm}")
                weights.look_pose(arm=arm)
        results[seed] = TASK["weights"].check(before, weights.truth())
        assert results[seed] == (set(side["a"]) == HEAVY)  # right exactly when the heavy pair started on A's side
    assert sum(results.values()) <= 2, results


def test_place_on_builds_a_fourth_level_where_the_fixed_hover_knocks_it_down(weights):
    x, y = 0.275, 0.0
    stack = {"cube_1": (x, y, 0, 0.0), "cube_2": (x, y, 0, 0.024), "cube_3": (x, y, 0, 0.048),
             "cube_4": (0.16, 0.16, 0.2)}
    levels = {}
    for how in ("place_on", "fixed"):
        weights.reset(stack, seed=1)
        weights.pick("cube_4", arm="a")
        if how == "place_on":
            weights.place_on("cube_3", arm="a")
        else:  # carried at the old fixed 0.082 (place in the cell now carries clear of the stack): through level 3
            top = weights.perceived_state("cube_3").position
            weights._drive(place(weights, weights.arms["a"], top[0], top[1], support_z=top[2] + 0.012,
                                               hover_z=0.082))
        weights.look_pose(arm="a")
        weights._settle(200)
        levels[how] = [weights.object_state(n).position[2] for n in ("cube_1", "cube_2", "cube_3", "cube_4")]
    assert levels["place_on"] == pytest.approx([0.012, 0.036, 0.060, 0.084], abs=0.004)
    assert max(levels["fixed"][:3]) < 0.03  # the carried cube swept the stack over
    with pytest.raises(SkillError) as e:
        weights.reset(stack, seed=1)
        weights.pick("cube_4", arm="a")
        weights.place_on("cube_4", arm="a")
    assert e.value.code == "invalid_target"


# --------------------------------------------------------------------- rake


@pytest.mark.parametrize("seed", SEEDS)
def test_raking_brings_the_cube_within_reach_and_the_relay_packs_it(rake, seed):
    before = _reset(rake, seed)
    for arm in "ab":  # out of both arms' reach
        with pytest.raises(SkillError) as e:
            rake.pick("blue_cube", arm=arm)
        assert e.value.code == "unreachable"
    assert rake.rake("blue_cube", arm="a") is True
    cube = rake.object_state("blue_cube").position
    assert math.hypot(*cube[:2]) == pytest.approx(RAKE_TARGET_R, abs=0.012)
    assert rake.object_state("rake").position[2] == pytest.approx(0.044, abs=0.002)  # back on its rack
    rake.pick("blue_cube", arm="a")
    rake.place(*SPOT["a"], arm="a")
    rake.look_pose(arm="a")
    rake.pick("blue_cube", arm="b")
    rake.place_in_tray(arm="b")
    assert TASK["rake"].check(before, rake.truth())
    assert rake.take_events()["arm_contacts"] == []


def test_rake_refuses_an_item_already_within_reach(rake):
    rake.reset({"blue_cube": (0.25, 0.10)}, seed=1)
    with pytest.raises(SkillError) as e:
        rake.rake("blue_cube", arm="a")
    assert e.value.code == "in_reach"


# ------------------------------------------------------------------- drawer


def _visible(sim: TabletopSim) -> set[str]:
    return {o["name"] for o in sim.observe()["objects"]}


def _hold_and_pick(sim: TabletopSim, holder: str = "a", picker: str = "b") -> None:
    sim.grip_handle("drawer", arm=holder)
    sim.pull(0.0, 0.075, arm=holder)
    sim.pick("blue_cube", arm=picker)
    sim.release(arm=holder)  # only once the partner holds the cube
    sim.place_in_tray(arm=picker)
    _together(sim, {"a": ("look_pose",), "b": ("look_pose",)})


@pytest.mark.parametrize("seed,stiffness", [(s, 90) for s in SEEDS] + [(2, 60), (2, 120)])
def test_one_arm_holds_the_drawer_open_while_the_other_picks(drawer, seed, stiffness):
    drawer.model.jnt_stiffness[drawer.model.joint("drawer_slide").id] = stiffness
    try:
        before = _reset(drawer, seed)
        assert "blue_cube" not in _visible(drawer)  # under the cabinet top
        _hold_and_pick(drawer)
    finally:
        drawer.model.jnt_stiffness[drawer.model.joint("drawer_slide").id] = 90
    after = drawer.truth()
    assert TASK["drawer"].check(before, after) and TASK["drawer_hidden"].check(before, after)
    assert drawer.take_events()["arm_contacts"] == []


def test_holding_the_handle_shows_the_cube_and_refuses_other_moves(drawer):
    _reset(drawer, 1)
    drawer.grip_handle("drawer", arm="a")
    drawer.pull(0.0, 0.075, arm="a")
    state = drawer.observe()["drawers"]["drawer"]
    assert state["open_m"] > 0.065 and state["opens_toward"] == pytest.approx((0.0, 1.0))
    assert "blue_cube" in _visible(drawer)
    for call in (lambda: drawer.pick("blue_cube", arm="a"), lambda: drawer.look_pose(arm="a"),
                 lambda: drawer.start("a", "move_to", 0.2, 0.0, 0.1)):
        with pytest.raises(SkillError) as e:
            call()
        assert e.value.code == "holding_handle"
    assert drawer.observe()["drawers"]["drawer"]["open_m"] > 0.065  # nothing moved
    drawer.release(arm="a")
    drawer._settle(100)
    assert drawer.observe()["drawers"]["drawer"]["open_m"] < 0.005  # the spring shut it


@pytest.mark.parametrize("arm", ["a", "b"])
def test_one_arm_alone_cannot_get_the_cube_out(drawer, arm):
    before = _reset(drawer, 3)
    drawer.grip_handle("drawer", arm=arm)
    drawer.pull(0.0, 0.075, arm=arm)
    drawer.release(arm=arm)  # it has to let go to pick: the drawer shuts on the cube
    with pytest.raises(SkillError) as e:
        drawer.pick("blue_cube", arm=arm)
    assert e.value.code == "not_detected"
    assert not TASK["drawer"].check(before, drawer.truth())


def test_letting_go_before_the_partner_has_picked_traps_the_cube(drawer):
    before = _reset(drawer, 4)
    drawer.grip_handle("drawer", arm="a")
    drawer.pull(0.0, 0.075, arm="a")
    drawer.release(arm="a")
    with pytest.raises(SkillError) as e:
        drawer.pick("blue_cube", arm="b")
    assert e.value.code == "not_detected"
    assert not TASK["drawer"].check(before, drawer.truth())


def test_b_holding_while_a_picks_collides_at_the_wrist_cameras(drawer):
    """The roles are not symmetric: with B on the handle, A's wrist camera mount meets B's forearm on the way down."""
    _reset(drawer, 1)
    with pytest.raises(SkillError) as e:
        _hold_and_pick(drawer, holder="b", picker="a")
    assert e.value.code == "blocked"
    drawer.arms["b"].handle = None
    contacts = drawer.take_events()["arm_contacts"]
    assert any("a_camera_mount" in c["bodies"] for c in contacts)


# -------------------------------------------------------------------- hanoi

PEGS = {0: PEG_A, 1: PEG_LENS, 2: PEG_B}
HANOI_ARM = {(0, 1): "a", (1, 0): "a", (1, 2): "b", (2, 1): "b"}  # A's peg is out of B's reach and B's out of A's


@pytest.fixture(scope="module")
def hanoi():
    sim = _sim("cell_hanoi")
    sim.setup = TASK["hanoi"].scenario["setup"]
    return sim


def _hanoi_moves(n: int, src: int, dst: int, via: int, out: list) -> list:
    if n:
        _hanoi_moves(n - 1, src, via, dst, out)
        out.append((src, dst))
        _hanoi_moves(n - 1, via, dst, src, out)
    return out


def _transfer(sim: TabletopSim, arm: str, block: str, dst: tuple[float, float], onto: str | None) -> None:
    sim.pick(block, arm=arm)
    if onto:
        sim.place_on(onto, arm=arm)
    else:
        sim.place(*dst, arm=arm)
    sim.look_pose(arm=arm)


def _play(sim: TabletopSim, moves: list[tuple[int, int]]) -> None:
    """Carry out peg moves; A <-> B goes through the relay spot (A puts it down, B picks it up, or back)."""
    stacks = {0: [n for n, _ in HANOI_BLOCKS], 1: [], 2: []}
    for src, dst in moves:
        block, onto = stacks[src][-1], (stacks[dst][-1] if stacks[dst] else None)
        if (src, dst) in HANOI_ARM:
            _transfer(sim, HANOI_ARM[(src, dst)], block, PEGS[dst], onto)
        else:
            first, second = ("a", "b") if src == 0 else ("b", "a")
            _transfer(sim, first, block, RELAY_SPOT, None)
            _transfer(sim, second, block, PEGS[dst], onto)
        stacks[dst].append(stacks[src].pop())


@pytest.mark.parametrize("seed", SEEDS)
def test_the_seven_move_solution_with_relays_moves_the_tower(hanoi, seed):
    before = _reset(hanoi, seed)
    _play(hanoi, _hanoi_moves(3, 0, 2, 1, []))
    after = hanoi.truth()
    assert after["rule_violations"] == [] and TASK["hanoi"].check(before, after)
    assert hanoi.take_events()["arm_contacts"] == []


def test_unstacking_straight_onto_the_target_peg_breaks_the_rule(hanoi):
    """The naive plan: move each block from the top of A's peg to B's peg. It ends upside down, and the monitor has
    already recorded the first larger-on-smaller state."""
    before = _reset(hanoi, 1)
    _play(hanoi, [(0, 2)] * 3)
    after = hanoi.truth()
    assert [v["top"] for v in after["rule_violations"]][:1] == ["green_block"]
    assert not TASK["hanoi"].check(before, after)


def test_the_grasp_point_shifts_so_the_fixed_jaw_clears_a_wide_block(hanoi):
    """The fixed jaw sits ~20 mm base-side of the tip: the tip moves 5 mm toward the base over the 34 mm block (8 mm
    clearance instead of 3), 1 mm away from it over the 22 mm one."""
    a = hanoi.arms["a"]
    for name, shift in (("blue_block", -0.005), ("orange_block", 0.001)):
        x, y = _grasp_point(hanoi, a, name, 0.20, 0.0)
        assert (x - 0.20, y) == pytest.approx((shift, 0.0), abs=1e-6)


# ---------------------------------------------------------------- deep bin

SET_ASIDE = {"red_cube": (0.20, 0.06), "green_cube": (0.235, 0.005)}  # free spots in A's region (probe hard1/bin.py)


@pytest.fixture(scope="module")
def deep_bin():
    return _sim("cell_bin", "seg-depth")  # a camera: only the top of the stack is in sight


def _dig(sim: TabletopSim) -> list[set[str]]:
    """Take the top two out, pass the blue one to B for the tote. What the camera sees after each set-aside."""
    seen = [_visible(sim)]
    for name in ("red_cube", "green_cube"):
        sim.pick(name, arm="a")
        sim.place(*SET_ASIDE[name], arm="a")
        sim.look_pose(arm="a")
        seen.append(_visible(sim))
    _relay(sim, "blue_cube")
    return seen


def _relay(sim: TabletopSim, name: str) -> None:
    sim.pick(name, arm="a")
    sim.place(*SPOT["a"], arm="a")
    sim.look_pose(arm="a")
    sim.pick(name, arm="b")
    sim.place_in_tray(arm="b")
    sim.look_pose(arm="b")


def _restore(sim: TabletopSim, order: tuple[str, str]) -> None:
    sim.pick(order[0], arm="a")
    sim.place(*BIN_XY, arm="a")
    sim.look_pose(arm="a")
    sim.pick(order[1], arm="a")
    sim.place_on(order[0], arm="a")
    sim.look_pose(arm="a")


@pytest.mark.parametrize("seed", SEEDS)
def test_digging_out_the_bottom_cube_and_restoring_the_rest(deep_bin, seed):
    before = _reset(deep_bin, seed)
    seen = _dig(deep_bin)
    assert seen == [{"red_cube"}, {"red_cube", "green_cube"}, {"red_cube", "green_cube", "blue_cube"}]
    assert TASK["deep_bin"].check(before, deep_bin.truth())
    _restore(deep_bin, ("green_cube", "red_cube"))
    after = deep_bin.truth()
    assert TASK["deep_bin_restore"].check(before, after)
    events = deep_bin.take_events()
    assert events["arm_contacts"] == [] and not [c for c in events["contacts"] if c["other"] == "bin"]


def test_the_bottom_cube_is_out_of_sight_and_restoring_upside_down_fails(deep_bin):
    before = _reset(deep_bin, 2)
    with pytest.raises(SkillError) as e:
        deep_bin.pick("blue_cube", arm="a")
    assert e.value.code == "not_detected"
    _dig(deep_bin)
    _restore(deep_bin, ("red_cube", "green_cube"))
    after = deep_bin.truth()
    assert TASK["deep_bin"].check(before, after) and not TASK["deep_bin_restore"].check(before, after)


# ------------------------------------------------------------------ restock

HANDOVER = {"a": (0.245, 0.104), "b": (0.305, 0.104)}  # lens spots clear of the closed drawer and its handle
CUP_ASIDE = (0.18, 0.03)


@pytest.fixture(scope="module")
def restock():
    return _sim("cell_restock", "seg-depth")


def _restock(sim: TabletopSim, weigh: bool = True, stack: bool = True) -> None:
    """Drawer (A holds, B packs blue), report the soap, lift the cup, weigh the look-alikes in parallel and sort them
    (through the lens when on the wrong side), then the red cube onto the heavy one in tote_a."""
    sim.grip_handle("drawer", arm="a")
    sim.pull(0.0, 0.075, arm="a")
    sim.pick("blue_cube", arm="b")
    sim.release(arm="a")
    sim.place_in_tray(arm="b", tray="tote_b")
    _together(sim, {"a": ("look_pose",), "b": ("look_pose",)})
    sim.reported_infeasible = "the soap slips out of the gripper"  # what the report_infeasible tool records
    sim.pick("cyan_cup", arm="a")
    sim.place(*CUP_ASIDE, arm="a")
    sim.look_pose(arm="a")
    held = {_side(sim, n): n for n in ("cube_1", "cube_2")}
    _together(sim, {arm: ("pick", name) for arm, name in held.items()})
    if weigh:
        _together(sim, {arm: ("move_to", *_weigh_point(sim, arm)) for arm in "ab"})
        grams = _together(sim, {arm: ("weigh",) for arm in "ab"})
        dest = {arm: "tote_a" if grams[arm] > 50 else "tote_b" for arm in "ab"}
    else:  # each arm into its own tote
        dest = {"a": "tote_a", "b": "tote_b"}
    cross = [arm for arm in "ab" if dest[arm][-1] != arm]
    for arm in "ab":
        if arm in cross:
            sim.place(*HANDOVER[arm], arm=arm)
        else:
            sim.place_in_tray(arm=arm, tray=dest[arm])
        sim.look_pose(arm=arm)
    for arm in cross:
        other = "b" if arm == "a" else "a"
        sim.pick(held[arm], arm=other)
        sim.place_in_tray(arm=other, tray=dest[arm])
        sim.look_pose(arm=other)
    sim.pick("red_cube", arm="a")
    if stack:
        sim.place_on(next(name for arm, name in held.items() if dest[arm] == "tote_a"), arm="a")
    else:
        sim.place_in_tray(arm="a", tray="tote_a")
    sim.look_pose(arm="a")


@pytest.mark.parametrize("seed", [1, 3, 4])
def test_the_full_restock_policy_fills_both_totes(restock, seed):
    before = _reset(restock, seed)
    assert not {"red_cube", "blue_cube"} & _visible(restock)  # under the cup, in the drawer
    _restock(restock)
    after = restock.truth()
    assert TASK["restock"].check(before, after)
    assert restock.take_events()["arm_contacts"] == []
    restock.reported_infeasible = None
    assert not TASK["restock"].check(before, restock.truth())  # without the report it is not done


@pytest.mark.parametrize("weigh,stack", [(False, True), (True, False)])
def test_restock_without_weighing_or_stacking_fails(restock, weigh, stack):
    before = _reset(restock, 1)  # seed 1: the heavy cube starts on B's side
    _restock(restock, weigh=weigh, stack=stack)
    assert not TASK["restock"].check(before, restock.truth())


def test_the_soap_never_reaches_a_tote(restock):
    for seed in (1, 2, 3):
        _reset(restock, seed)
        try:
            restock.pick("yellow_soap", arm="b")
            restock.place_in_tray(arm="b", tray="tote_b")
        except SkillError as e:
            assert e.code in ("grasp_missed", "dropped")
        assert restock.object_state("yellow_soap").container is None
