"""The cell skills as MCP tools: place_on, weigh, grip_handle / pull / release, rake, place_in_tray by tray name. Each
runs through the lockstep clock, keeps its failure code, and the safety gate bounds pull. The single-arm tool list the
model sees is unchanged."""

from __future__ import annotations

import asyncio
import faulthandler
import math

import pytest
from mcp.client import Client

import robomcp.server.app as server
from robomcp.robot import safety
from robomcp.agent.harness import model_tools
from robomcp.robot.perception import make_perception
from robomcp.robot.primitives.rake import RAKE_TARGET_R
from robomcp.robot.primitives.weigh import WEIGH_MIN_R
from robomcp.robot.sim import TabletopSim

TIMEOUT_S = 60.0


@pytest.fixture(autouse=True)
def hard_timeout():
    faulthandler.dump_traceback_later(2 * TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


_SIMS: dict[str, TabletopSim] = {}


def use(scene: str, perception: str = "oracle") -> TabletopSim:
    """The server on a (cached) sim of `scene`, a fresh clock, no episode log."""
    sim = _SIMS.get(scene) or _SIMS.setdefault(scene, TabletopSim(scene=scene))
    sim._live_dir = None
    sim.perception = make_perception(perception)
    sim.slip, sim.setup, sim.coworker_after = 0.0, {}, 0
    server.env.sim, server.env.clock, server.env.episode = sim, server.Clock(server.env), None
    return sim


def tool(name: str, **args):
    return getattr(server, name)(**args)


def _obj(scene: dict, name: str) -> dict:
    return next(o for o in scene["objects"] if o["name"] == name)


def _toward(base: tuple[float, float], p, r: float, z: float) -> tuple[float, float, float]:
    """The point `r` from `base` on the line toward p, at height z."""
    d = math.dist(base, p[:2])
    return base[0] + r * (p[0] - base[0]) / d, base[1] + r * (p[1] - base[1]) / d, z


def test_weigh_answers_grams_and_refuses_near_the_base():
    use("cell_weights")

    async def go():
        await tool("reset_scene", seed=1)
        scene = await tool("get_scene")
        name = min((o for o in scene["objects"] if o["name"].startswith("cube")), key=lambda o: o["position"][0])
        empty = await tool("weigh", arm="a")
        assert (await tool("pick", object_name=name["name"], arm="a"))["ok"]
        near = await tool("move_to", **dict(zip("xyz", _toward((0, 0), name["position"], 0.20, 0.082))), arm="a")
        close = await tool("weigh", arm="a")
        await tool("move_to", **dict(zip("xyz", _toward((0, 0), name["position"], 0.28, 0.082))), arm="a")
        return name["name"], empty, near, close, await tool("weigh", arm="a")

    name, empty, near, close, weighed = run(go())
    assert empty["error"] == "not_holding" and near["ok"]
    assert close["error"] == "too_close_to_weigh" and f"{WEIGH_MIN_R} m" in close["message"]
    true_g = 1000 * float(server.env.sim.model.body(name).mass[0])
    assert weighed["ok"] and abs(weighed["grams"] - 0.95 * true_g) < 0.06 * true_g + 3
    assert weighed["message"] == f"weighed {weighed['grams']} g" and "scene" in weighed


def test_run_parallel_weighs_with_both_arms_and_reports_each_reading():
    use("cell_weights")

    async def go():
        await tool("reset_scene", seed=2)
        cubes = [o for o in (await tool("get_scene"))["objects"] if o["name"].startswith("cube")]
        held = {"a": min(cubes, key=lambda o: o["position"][0]), "b": max(cubes, key=lambda o: o["position"][0])}
        await tool("run_parallel", calls=[{"tool": "pick", "args": {"object_name": o["name"], "arm": arm}}
                                          for arm, o in held.items()])
        base = {"a": (0.0, 0.0), "b": (0.55, 0.0)}
        await tool("run_parallel", calls=[
            {"tool": "move_to", "args": {**dict(zip("xyz", _toward(base[arm], o["position"], 0.28, 0.082))),
                                         "arm": arm}} for arm, o in held.items()])
        out = await tool("run_parallel", calls=[{"tool": "weigh", "args": {"arm": arm}} for arm in "ab"])
        return held, out

    held, out = run(go())
    assert out["ok"] and [r["arm"] for r in out["results"]] == ["a", "b"]
    assert out["results"][0]["start_step"] == out["results"][1]["start_step"]
    for arm, r in zip("ab", out["results"]):
        true_g = 1000 * float(server.env.sim.model.body(held[arm]["name"]).mass[0])
        assert abs(r["grams"] - 0.95 * true_g) < 0.06 * true_g + 3


def test_place_in_tray_takes_a_tray_by_name():
    use("cell_weights")

    async def go():
        await tool("reset_scene", seed=1)
        scene = await tool("get_scene")
        name = min((o for o in scene["objects"] if o["name"].startswith("cube")), key=lambda o: o["position"][0])
        await tool("pick", object_name=name["name"], arm="a")
        unknown = await tool("place_in_tray", tray="tote_c", arm="a")
        return name["name"], scene, unknown, await tool("place_in_tray", tray="tote_a", arm="a")

    name, scene, unknown, placed = run(go())
    assert set(scene["trays"]) == {"tote_a", "tote_b"} and "tray" not in scene
    assert unknown["error"] == "unknown_object" and "tote_a" in unknown["message"]
    assert placed["ok"] and _obj(placed["scene"], name)["container"] == "tote_a"


def test_drawer_tools_hold_the_drawer_open_and_refuse_other_moves():
    use("cell_drawer", "seg-depth")

    async def go():
        await tool("reset_scene", seed=1)
        closed = await tool("get_scene")
        not_held = await tool("pull", dx=0.0, dy=0.075, arm="a")
        gripped = await tool("grip_handle", drawer="drawer", arm="a")
        busy = await tool("pick", object_name="red_cube", arm="a")
        too_far = await tool("pull", dx=0.0, dy=0.3, arm="a")
        pulled = await tool("pull", dx=0.0, dy=0.075, arm="a")
        released = await tool("release", arm="a")
        await tool("wait", seconds=0.5, arm="a")
        return closed, not_held, gripped, busy, too_far, pulled, released, await tool("get_scene")

    closed, not_held, gripped, busy, too_far, pulled, released, shut = run(go())
    assert "blue_cube" not in {o["name"] for o in closed["objects"]}
    assert closed["drawers"]["drawer"]["opens_toward"] == pytest.approx((0.0, 1.0))
    assert not_held["error"] == "not_holding" and gripped["ok"]
    assert busy["error"] == "holding_handle"
    assert too_far["error"] == "gate_blocked" and too_far["blocked"]
    assert too_far["scene"]["drawers"]["drawer"]["open_m"] < 0.005  # blocked before anything moved
    assert pulled["ok"] and pulled["scene"]["drawers"]["drawer"]["open_m"] > 0.065
    assert "blue_cube" in {o["name"] for o in pulled["scene"]["objects"]}  # open: in the camera's view
    assert released["ok"] and shut["drawers"]["drawer"]["open_m"] < 0.005  # the spring shut it


def test_rake_pulls_the_cube_in_and_then_refuses_it_as_in_reach():
    use("cell_rake")

    async def go():
        await tool("reset_scene", seed=1)
        out_of_reach = await tool("pick", object_name="blue_cube", arm="a")
        raked = await tool("rake", object_name="blue_cube", arm="a")
        return out_of_reach, raked, await tool("rake", object_name="blue_cube", arm="a")

    out_of_reach, raked, again = run(go())
    assert out_of_reach["error"] == "unreachable"
    assert raked["ok"] and math.hypot(*_obj(raked["scene"], "blue_cube")["position"][:2]) == pytest.approx(
        RAKE_TARGET_R, abs=0.012)
    assert again["error"] == "in_reach"


def test_place_on_stacks_and_refuses_the_object_in_the_gripper():
    use("cell_hanoi")

    async def go():
        await tool("reset_scene", seed=1)
        await tool("pick", object_name="orange_block", arm="a")
        onto_itself = await tool("place_on", object_name="orange_block", arm="a")
        await tool("place_at", x=0.245, y=0.0, arm="a")
        await tool("pick", object_name="green_block", arm="a")
        return onto_itself, await tool("place_on", object_name="orange_block", arm="a")

    onto_itself, stacked = run(go())
    assert onto_itself["error"] == "invalid_target"
    green, orange = _obj(stacked["scene"], "green_block")["position"], _obj(stacked["scene"], "orange_block")["position"]
    assert stacked["ok"] and math.dist(green[:2], orange[:2]) < 0.01 and green[2] - orange[2] == pytest.approx(
        0.025, abs=0.004)


def test_safety_gate_bounds_pull():
    assert safety.check("pull", {"dx": 0.0, "dy": 0.075}) is None
    assert safety.check("pull", {"dx": -0.06, "dy": 0.08}) is None  # exactly 0.10 m
    assert "longer than 0.1 m" in safety.check("pull", {"dx": 0.0, "dy": 0.3})
    assert "not a finite number" in safety.check("pull", {"dx": float("nan"), "dy": 0.0})
    assert "not a finite number" in safety.check("pull", {"dx": True, "dy": 0.0})
    # a displacement, not a point: the arm's frame does not matter
    assert safety.check("pull", {"dx": 0.0, "dy": 0.075}, base=(0.55, 0.0), yaw=math.pi, arm="b") is None
    assert {"place_on", "weigh", "grip_handle", "release", "rake"}.isdisjoint(safety.GATED_TOOLS)


def test_single_arm_scenes_offer_the_model_the_same_tools_as_before():
    use("tabletop")

    async def go():
        async with Client(server.server, mode="legacy") as client:
            return (await client.list_tools()).tools

    # model_tools edits the schemas it is given (the harness lists tools afresh for every run): one list each
    single = {t["function"]["name"]: t["function"]["parameters"] for t in model_tools(run(go()), multi_arm=False)}
    assert set(single) == {"get_scene", "pick", "place_in_tray", "place_at", "move_to", "set_gripper", "go_home",
                           "report_infeasible"}
    assert single["place_in_tray"]["properties"] == {}
    multi = {t["function"]["name"]: t["function"]["parameters"] for t in model_tools(run(go()), multi_arm=True)}
    assert {"place_on", "weigh", "grip_handle", "pull", "release", "rake", "park", "wait"} <= set(multi)
    assert multi["place_in_tray"]["properties"]["tray"]["type"] == "string"
    assert multi["pull"]["required"] == ["dx", "dy"]
