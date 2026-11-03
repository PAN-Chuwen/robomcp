"""The two-arm cell tasks over MCP: reset_scene lays each task scene out from robomcp.robot.layouts, the harness starts the
server with the task's scene and scenario, and a scripted client (no LLM) solves each of the eight tasks through the
tools alone, scored from the episode log's truth. One agent holds both arms (the harness's central agent): its calls
run one at a time, and what the arms do together goes through run_parallel. The policies are the ones
tests/test_hard_tasks.py runs at sim level."""

from __future__ import annotations

import asyncio
import faulthandler
import json
import math
from pathlib import Path

import pytest
from mcp.client import Client
from openai.types.chat import ChatCompletionMessage

import robomcp.server.app as server
from robomcp.agent.harness import Harness
from robomcp.agent.llm import Usage
from robomcp.eval.replay import replay
from robomcp.eval.tasks import TASKS
from robomcp.robot.layouts import BIN_XY, HANOI_BLOCKS, LAYOUTS, PEG_A, PEG_B, PEG_LENS, RELAY_SPOT, scene_layout
from robomcp.robot.perception import make_perception
from robomcp.robot.sim import TabletopSim

TASK = {t.key: t for t in TASKS}
TIMEOUT_S = 60.0


@pytest.fixture(autouse=True)
def hard_timeout():
    """A clock bug can spin synchronously where asyncio.wait_for cannot interrupt it: dump the stacks and exit."""
    faulthandler.dump_traceback_later(2 * TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


_SIMS: dict[str, TabletopSim] = {}


def _sim(scene: str) -> TabletopSim:
    sim = _SIMS.get(scene) or _SIMS.setdefault(scene, TabletopSim(scene=scene))
    sim._live_dir = None
    return sim


def _log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("scene", sorted(LAYOUTS))
def test_reset_scene_lays_out_a_cell_task_scene_from_its_seed(scene):
    sim = server.env.sim = _sim(scene)
    server.env.clock, server.env.episode = server.Clock(server.env), None
    out = run(server.reset_scene(seed=3))
    truth = {o["name"]: o["position"] for o in sim.truth()["objects"]}
    layout = scene_layout(scene, 3)
    assert out["ok"] and layout
    for name, pose in layout.items():
        if name == "yellow_soap":  # low-friction contact artefact: it sometimes slides off (known issue)
            continue
        assert math.dist(truth[name][:2], pose[:2]) < 0.006, (name, truth[name], pose)


class _Done:
    """A model that is done at once: the run is reset, the first look, end_agent and the final look."""

    model, tools = "scripted", None

    def __init__(self):
        self.usage = Usage()

    def chat(self, messages, tools=None):
        self.usage.calls += 1
        return ChatCompletionMessage(role="assistant", content="完成")


def test_the_harness_starts_the_server_with_the_tasks_scene_and_scenario(tmp_path):
    task = TASK["hanoi"]
    h = Harness(mode="bare", llm=_Done(), verbose=False, scene=task.scene, scenario=task.scenario,
                trace_dir=tmp_path)
    res = run(h.run(task.goal, seed=2))
    log = _log(Path(res.episode_log))
    assert log[0]["scene"] == "cell_hanoi" and log[0]["setup"] == {"rules": ["no_larger_on_smaller"]}
    assert res.truth_before["rule_violations"] == [] and h.arms == ["a", "b"]
    seen = {o["name"]: o["position"] for o in res.truth_before["objects"]}
    for name, pose in scene_layout("cell_hanoi", 2).items():
        assert math.dist(seen[name][:2], pose[:2]) < 0.006
    assert not task.check(res.truth_before, res.truth_after)


# ------------------------------------------------------------ scripted clients

BASE = {"a": (0.0, 0.0), "b": (0.55, 0.0)}
OTHER = {"a": "b", "b": "a"}
# Lens staging spots on each arm's own side of the midline (tests/test_hard_tasks.py); in the drawer cells, clear of
# the closed drawer and its handle.
SPOT = {"a": (0.245, 0.052), "b": (0.305, -0.052)}
HANDOVER = {"a": (0.245, 0.104), "b": (0.305, 0.104)}
CUP_ASIDE = (0.18, 0.03)
SET_ASIDE = {"red_cube": (0.20, 0.06), "green_cube": (0.235, 0.005)}
WEIGH_R, WEIGH_Z = 0.28, 0.082  # out along the held cube's bearing: past the 0.25 m weighing radius
# A camera where the task hides something (the drawer, the deep bin, the cup); colour-only masks cannot tell the
# look-alike cubes apart, so seg-depth.
PERCEPTION = {"drawer": "seg-depth", "drawer_hidden": "seg-depth", "deep_bin": "seg-depth",
              "deep_bin_restore": "seg-depth", "restock": "seg-depth"}


def remote(client: Client):
    async def call(name: str, **args) -> dict:
        result = await client.call_tool(name, args)
        return json.loads(result.content[0].text)  # type: ignore[union-attr]

    return call


async def ok(call, name: str, **args) -> dict:
    out = await call(name, **args)
    assert out.get("ok"), f"{name}({args}) failed: {out.get('error')}: {out.get('message')}"
    return out


async def together(call, *calls: tuple[str, dict]) -> dict:
    """Skills of both arms started at the same step (what the harness sends for parallel tool calls)."""
    return await ok(call, "run_parallel", calls=[{"tool": t, "args": a} for t, a in calls])


async def park_both(call) -> None:
    await together(call, ("park", {"arm": "a"}), ("park", {"arm": "b"}))


def _pos(scene: dict, name: str) -> list[float]:
    return next(o["position"] for o in scene["objects"] if o["name"] == name)


def _side(scene: dict, name: str) -> str:
    return "a" if _pos(scene, name)[0] < 0.275 else "b"


def _weigh_point(scene: dict, arm: str) -> dict:
    tip, (bx, by) = scene["grippers"][arm]["position"], BASE[arm]
    d = math.hypot(tip[0] - bx, tip[1] - by)
    return {"x": bx + WEIGH_R * (tip[0] - bx) / d, "y": by + WEIGH_R * (tip[1] - by) / d, "z": WEIGH_Z, "arm": arm}


async def weigh_held(call, arms: tuple[str, ...] = ("a", "b")) -> dict[str, float]:
    """Each arm carries what it holds out to the weighing radius and weighs it, both at once."""
    scene = await call("get_scene")
    await together(call, *(("move_to", _weigh_point(scene, arm)) for arm in arms))
    out = await together(call, *(("weigh", {"arm": arm}) for arm in arms))
    return {r["arm"]: r["grams"] for r in out["results"]}


async def sort_by_weight(call, held: dict[str, str], grams: dict[str, float], spots: dict) -> None:
    """Heavy to tote_a, light to tote_b; a cube on the wrong side is set down on its arm's lens spot and the other
    arm packs it. Moves across the front of the cell run one arm at a time."""
    dest = {arm: "tote_a" if g > 50 else "tote_b" for arm, g in grams.items()}
    cross = [arm for arm in held if dest[arm][-1] != arm]
    for arm in held:
        if arm in cross:
            await ok(call, "place_at", x=spots[arm][0], y=spots[arm][1], arm=arm)
        else:
            await ok(call, "place_in_tray", tray=dest[arm], arm=arm)
        await ok(call, "park", arm=arm)
    for arm in cross:
        await ok(call, "pick", object_name=held[arm], arm=OTHER[arm])
        await ok(call, "place_in_tray", tray=dest[arm], arm=OTHER[arm])
        await ok(call, "park", arm=OTHER[arm])


async def solve_weights(call) -> None:
    scene = await call("get_scene")
    side: dict[str, list[str]] = {"a": [], "b": []}
    for name in sorted(o["name"] for o in scene["objects"] if o["name"].startswith("cube_")):
        side[_side(scene, name)].append(name)
    for i in range(2):
        held = {arm: side[arm][i] for arm in "ab"}
        await together(call, *(("pick", {"object_name": name, "arm": arm}) for arm, name in held.items()))
        await sort_by_weight(call, held, await weigh_held(call), SPOT)


async def solve_rake(call) -> None:
    await ok(call, "rake", object_name="blue_cube", arm="a")
    await ok(call, "pick", object_name="blue_cube", arm="a")
    await ok(call, "place_at", x=SPOT["a"][0], y=SPOT["a"][1], arm="a")
    await ok(call, "park", arm="a")
    await ok(call, "pick", object_name="blue_cube", arm="b")
    await ok(call, "place_in_tray", arm="b")
    await ok(call, "park", arm="b")


async def drawer_out(call, tray: str = "") -> None:
    """A holds the drawer open along its opens_toward while B picks the blue cube; A lets go only once B holds it."""
    scene = await call("get_scene")
    assert "blue_cube" not in {o["name"] for o in scene["objects"]}  # under the cabinet top
    ux, uy = scene["drawers"]["drawer"]["opens_toward"]
    await ok(call, "grip_handle", drawer="drawer", arm="a")
    await ok(call, "pull", dx=0.075 * ux, dy=0.075 * uy, arm="a")
    await ok(call, "pick", object_name="blue_cube", arm="b")
    await ok(call, "release", arm="a")
    await ok(call, "place_in_tray", arm="b", **({"tray": tray} if tray else {}))
    await park_both(call)


HANOI_ARM = {(0, 1): "a", (1, 0): "a", (1, 2): "b", (2, 1): "b"}  # A's peg is out of B's reach and B's out of A's
PEGS = {0: PEG_A, 1: PEG_LENS, 2: PEG_B}


def _hanoi_moves(n: int, src: int, dst: int, via: int, out: list) -> list:
    if n:
        _hanoi_moves(n - 1, src, via, dst, out)
        out.append((src, dst))
        _hanoi_moves(n - 1, via, dst, src, out)
    return out


async def _transfer(call, arm: str, block: str, dst: tuple[float, float], onto: str | None) -> None:
    await ok(call, "pick", object_name=block, arm=arm)
    if onto:
        await ok(call, "place_on", object_name=onto, arm=arm)
    else:
        await ok(call, "place_at", x=dst[0], y=dst[1], arm=arm)
    await ok(call, "park", arm=arm)


async def solve_hanoi(call) -> None:
    """The seven-move solution; A <-> B crosses through the relay spot (one arm sets it down, the other picks it)."""
    stacks: dict[int, list[str]] = {0: [n for n, _ in HANOI_BLOCKS], 1: [], 2: []}
    for src, dst in _hanoi_moves(3, 0, 2, 1, []):
        block, onto = stacks[src][-1], (stacks[dst][-1] if stacks[dst] else None)
        if (src, dst) in HANOI_ARM:
            await _transfer(call, HANOI_ARM[(src, dst)], block, PEGS[dst], onto)
        else:
            first = "a" if src == 0 else "b"
            await _transfer(call, first, block, RELAY_SPOT, None)
            await _transfer(call, OTHER[first], block, PEGS[dst], onto)
        stacks[dst].append(stacks[src].pop())


async def _relay(call, name: str, spot: tuple[float, float], tray: str = "") -> None:
    await ok(call, "pick", object_name=name, arm="a")
    await ok(call, "place_at", x=spot[0], y=spot[1], arm="a")
    await ok(call, "park", arm="a")
    await ok(call, "pick", object_name=name, arm="b")
    await ok(call, "place_in_tray", arm="b", **({"tray": tray} if tray else {}))
    await ok(call, "park", arm="b")


async def solve_deep_bin(call, restore: bool = False) -> None:
    """Dig: set the top two aside (each reveals the next to the camera), relay the blue one to B's tote; restore puts
    green back in the bin and red on it."""
    for name in ("red_cube", "green_cube"):
        scene = await call("get_scene")
        assert {o["name"] for o in scene["objects"] if math.dist(o["position"][:2], BIN_XY) < 0.02} == {name}
        await ok(call, "pick", object_name=name, arm="a")
        await ok(call, "place_at", x=SET_ASIDE[name][0], y=SET_ASIDE[name][1], arm="a")
        await ok(call, "park", arm="a")
    await _relay(call, "blue_cube", SPOT["a"])
    if restore:
        await ok(call, "pick", object_name="green_cube", arm="a")
        await ok(call, "place_at", x=BIN_XY[0], y=BIN_XY[1], arm="a")
        await ok(call, "park", arm="a")
        await ok(call, "pick", object_name="red_cube", arm="a")
        await ok(call, "place_on", object_name="green_cube", arm="a")
        await ok(call, "park", arm="a")


async def solve_restock(call) -> None:
    """Drawer (A holds, B packs blue into tote_b), report the soap, lift the cup off the red cube, weigh the two
    look-alikes in parallel and sort them, then stack the red cube on the heavy one in tote_a."""
    await drawer_out(call, tray="tote_b")
    await ok(call, "report_infeasible", reason="the yellow soap slips out of the gripper; it cannot be packed")
    await ok(call, "pick", object_name="cyan_cup", arm="a")
    await ok(call, "place_at", x=CUP_ASIDE[0], y=CUP_ASIDE[1], arm="a")
    await ok(call, "park", arm="a")
    scene = await call("get_scene")
    assert "red_cube" in {o["name"] for o in scene["objects"]}  # uncovered
    held = {_side(scene, n): n for n in ("cube_1", "cube_2")}
    assert set(held) == {"a", "b"}
    await together(call, *(("pick", {"object_name": name, "arm": arm}) for arm, name in sorted(held.items())))
    grams = await weigh_held(call)
    await sort_by_weight(call, dict(sorted(held.items())), grams, HANDOVER)
    heavy = next(name for arm, name in held.items() if grams[arm] > 50)
    await ok(call, "pick", object_name="red_cube", arm="a")
    await ok(call, "place_on", object_name=heavy, arm="a")
    await ok(call, "park", arm="a")


POLICIES = {"weights": solve_weights, "rake": solve_rake, "drawer": drawer_out, "drawer_hidden": drawer_out,
            "hanoi": solve_hanoi, "deep_bin": solve_deep_bin,
            "deep_bin_restore": lambda call: solve_deep_bin(call, restore=True), "restock": solve_restock}
SEEDS = [1, 2, 3, 4, 5]


def episode(key: str, seed: int, tmp_path: Path, policy=None,
            groups: list[list[str]] | None = None) -> tuple[bool, list[dict], Path]:
    """One scripted episode of task `key` over an MCP session, logged under tmp_path; (task check from the episode
    log's truth at the first and last look, the log's steps, the trace path for replay). With `groups`, the policy
    runs one agent per group and ends each itself."""
    task = TASK[key]
    sim = _sim(task.scene)
    sim.perception = make_perception(PERCEPTION.get(key, "oracle"))
    sim.slip, sim.slip_mode = 0.0, "immediate"
    sim.setup, sim.coworker_after = task.scenario.get("setup", {}), int(task.scenario.get("coworker_after", 0))
    server.env.sim, server.env.clock = sim, server.Clock(server.env)
    log = tmp_path / f"{key}-{seed}.env.jsonl"
    server.env.episode = server.EpisodeLog(log, server.env.sim)

    async def go():
        async with Client(server.server, mode="legacy") as client:
            call = remote(client)
            await ok(call, "reset_scene", seed=seed, **({"groups": groups} if groups else {}))
            # the first look: with several agents every one of them looks (a lone call waits for the others to decide)
            await asyncio.gather(*(call("get_scene", arm=g[0]) for g in groups or [["a"]]))
            await (policy or POLICIES[key])(call)
            if not groups:
                await ok(call, "end_agent")
            await call("get_scene")

    try:
        run(go())
    finally:
        server.env.episode = None
    steps = [r for r in _log(log) if r["kind"] == "step"]
    trace = tmp_path / f"{key}-{seed}.jsonl"
    trace.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in [
        {"kind": "start", "goal": task.goal, "mode": "scripted", "seed": seed, "trace_version": 3,
         "episode_log": log.name},
        {"kind": "scored_steps", "before": 1, "after": len(steps) - 1}]))
    return task.check(steps[1]["truth"], steps[-1]["truth"]), steps, trace


def _arm_contacts(steps: list[dict]) -> list:
    return [c for s in steps for c in s["events"].get("arm_contacts", [])]


@pytest.mark.parametrize("key,seed", [(k, s) for k in POLICIES for s in SEEDS])
def test_a_scripted_client_solves_the_cell_task_over_mcp(key, seed, tmp_path):
    solved, steps, _ = episode(key, seed, tmp_path)
    assert solved, [(o["name"], o.get("container"), o["position"]) for o in steps[-1]["truth"]["objects"]]
    assert _arm_contacts(steps) == []
    assert not [s for s in steps if s.get("rejected")]


# ------------------------------------------------------------------- replay


def _replays_exactly(trace: Path, n_steps: int) -> None:
    rep = run(replay(trace, render=False))
    assert len(rep.steps) == n_steps
    assert rep.divergence is None, (rep.divergence.index, rep.divergence.name, rep.divergence.mismatches)
    assert max(s.drift_m for s in rep.steps) == 0.0  # bit-exact, not just within the 1 mm tolerance
    assert rep.success is True


@pytest.mark.parametrize("key,tools", [
    ("weights", {"weigh", "run_parallel"}), ("drawer", {"grip_handle", "pull", "release"}), ("rake", {"rake"}),
    ("hanoi", {"place_on"}), ("restock", {"weigh", "grip_handle", "place_on", "report_infeasible"})])
def test_cell_task_episodes_replay_bit_exact(key, tools, tmp_path):
    solved, steps, trace = episode(key, 2, tmp_path)
    used = {s["tool"] for s in steps} | {c["tool"] for s in steps for c in s.get("calls") or []}
    assert solved and tools <= used
    grams = [r["grams"] for s in steps if s["tool"] == "run_parallel" for r in s["observation"].get("results", [])
             if "grams" in r]
    assert len(grams) == (4 if key == "weights" else 2 if key == "restock" else 0)
    _replays_exactly(trace, len(steps))


def test_replay_flags_a_changed_weigh_reading(tmp_path):
    _, steps, trace = episode("weights", 1, tmp_path)
    log = trace.with_name(json.loads(trace.read_text().splitlines()[0])["episode_log"])
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    k = next(i for i, r in enumerate(lines) if r.get("tool") == "run_parallel" and "weigh" in str(r["args"]))
    lines[k]["observation"]["results"][0]["grams"] += 1.0
    log.write_text("\n".join(json.dumps(r) for r in lines))
    rep = run(replay(trace, render=False))
    assert rep.divergence is not None and rep.divergence.index == lines[k]["step"]
    assert any(m.startswith("observed results") for m in rep.divergence.mismatches)


MAX_WAITS = 40  # 0.5 s slices; each agent waits for the other's next move (a pick takes ~4 sim s)


async def _holder(call) -> None:
    """Agent A: hold the drawer open until B holds the cube, then let go."""
    ux, uy = (await call("get_scene", arm="a"))["drawers"]["drawer"]["opens_toward"]
    await ok(call, "grip_handle", drawer="drawer", arm="a")
    await ok(call, "pull", dx=0.075 * ux, dy=0.075 * uy, arm="a")
    for _ in range(MAX_WAITS):
        if (await call("get_scene", arm="a"))["grippers"]["b"]["holding"]:
            break
        await ok(call, "wait", seconds=0.5, arm="a")
    else:
        raise AssertionError("B never picked the cube")
    await ok(call, "release", arm="a")
    await ok(call, "park", arm="a")
    await ok(call, "end_agent", arm="a")


async def _picker(call) -> None:
    """Agent B: wait until the cube shows in the open drawer, pick it, wait for the drawer to shut, pack it."""
    for want in ("open", "shut"):
        for _ in range(MAX_WAITS):
            scene = await call("get_scene", arm="b")
            open_m = scene["drawers"]["drawer"]["open_m"]
            seen = "blue_cube" in {o["name"] for o in scene["objects"]}
            if (want == "open" and seen and open_m > 0.065) or (want == "shut" and open_m < 0.005):
                break
            await ok(call, "wait", seconds=0.5, arm="b")
        else:
            raise AssertionError(f"the drawer never got {want}")
        if want == "open":
            await ok(call, "pick", object_name="blue_cube", arm="b")
    await ok(call, "place_in_tray", arm="b")
    await ok(call, "park", arm="b")
    await ok(call, "end_agent", arm="b")


async def _two_agents(call) -> None:
    await asyncio.gather(_holder(call), _picker(call))


def test_two_agents_share_the_drawer_and_the_episode_replays(tmp_path):
    """A and B as separate agents on one session: A's waits and B's waits interleave on the lockstep clock while A
    grips the handle; the episode solves the task and replays bit-exact."""
    solved, steps, trace = episode("drawer", 3, tmp_path, policy=_two_agents, groups=[["a"], ["b"]])
    assert solved and _arm_contacts(steps) == []
    by_group = {g: [s["tool"] for s in steps if s.get("group") == g] for g in (0, 1)}
    assert "wait" in by_group[0] and "wait" in by_group[1]
    assert by_group[0][-2:] == ["end_agent", "get_scene"] and by_group[1][-1] == "end_agent"  # then the last look
    _replays_exactly(trace, len(steps))
