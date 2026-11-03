"""The MCP tools on the two-arm cell: the lockstep clock and agent groups, run_parallel, wait, rejected calls, the
safety gate per arm, replay of a cell episode, and the harness turning parallel tool calls into run_parallel."""

from __future__ import annotations

import asyncio
import faulthandler
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from mcp.client import Client
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

import robomcp.server.app as server
from robomcp.robot import safety
from robomcp.agent.harness import TRACE_VERSION, Harness
from robomcp.agent.llm import Usage
from robomcp.eval.replay import replay
from robomcp.robot.sim import TabletopSim

LENS = (0.275, 0.05)  # a staging spot both arms reach (docs/multi-arm-plan.md)
B_BASE, B_REACH = (0.55, 0.0), (0.12, 0.35)  # arm b's base and the ring it reaches
TWO_AGENTS = [["a"], ["b"]]
TIMEOUT_S = 60.0  # wall time for one test's event loop; a handover takes ~2 s
MAX_WAITS = 30  # arm b's 1 s waits for the cube: a's pick + place + park take ~11 sim s


@pytest.fixture(autouse=True)
def hard_timeout():
    """A clock bug can spin synchronously where asyncio.wait_for cannot interrupt it: dump every thread's stack and
    exit instead of hanging the suite."""
    faulthandler.dump_traceback_later(2 * TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


@pytest.fixture(scope="module")
def cell_sim():
    sim = TabletopSim(scene="cell")
    sim._live_dir = None
    return sim


@pytest.fixture
def cell(cell_sim):
    server.env.sim, server.env.episode, server.env.clock = cell_sim, None, server.Clock(server.env)
    cell_sim.slip, cell_sim.slip_mode = 0.0, "immediate"
    cell_sim.take_events()
    yield cell_sim
    server.env.episode = None


def direct(name: str, **args) -> asyncio.Future:
    return getattr(server, name)(**args)


def remote(client: Client):
    async def call(name: str, **args) -> dict:
        result = await client.call_tool(name, args)
        return json.loads(result.content[0].text)  # type: ignore[union-attr]

    return call


def _obj(scene: dict, name: str) -> dict | None:
    return next((o for o in scene["objects"] if o["name"] == name), None)


async def agent_a(call) -> list[dict]:
    """Arm a puts the red cube (only it reaches it) on the shared spot, then gets out of the way."""
    return [await call("pick", object_name="red_cube", arm="a"),
            await call("place_at", x=LENS[0], y=LENS[1], arm="a"),
            await call("park", arm="a"), await call("end_agent", arm="a")]


def _b_reaches(p) -> bool:
    return B_REACH[0] <= math.dist(p[:2], B_BASE) <= B_REACH[1]


async def agent_b(call, delay: float = 0.0) -> list[dict]:
    """Arm b waits in 1 s slices until the cube rests where it reaches (the shared spot, or wherever a slip left
    it) and arm a is clear, then packs it. `delay` is wall time before every call: it must not change anything."""
    out = []
    for _ in range(MAX_WAITS):
        await asyncio.sleep(delay)
        scene = await call("get_scene", arm="b")
        out.append(scene)
        red = _obj(scene, "red_cube")
        if red and _b_reaches(red["position"]) and not red["lifted"] and scene["grippers"]["a"]["position"][2] > 0.15:
            break
        await asyncio.sleep(delay)
        out.append(await call("wait", seconds=1.0, arm="b"))
    else:
        raise AssertionError(f"arm b waited {MAX_WAITS} s and never saw the red cube resting within its reach with "
                             f"arm a clear: red {red}, arm a {scene.get('grippers', {}).get('a')}")
    for name, args in [("pick", {"object_name": "red_cube"}), ("place_in_tray", {}), ("end_agent", {})]:
        await asyncio.sleep(delay)
        out.append(await call(name, **args, arm="b"))
    return out


def _log_steps(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()][1:]


async def _handover(call, delay: float = 0.0) -> tuple[list[dict], list[dict]]:
    await call("reset_scene", groups=TWO_AGENTS)
    a, b = await asyncio.gather(agent_a(call), agent_b(call, delay))
    return a, b


def test_two_agents_hand_over_through_one_mcp_session(cell, tmp_path):
    """Two agents share one client and send concurrent requests; the SDK serves them concurrently."""

    async def go():
        async with Client(server.server, mode="legacy") as client:
            return await _handover(remote(client))

    server.env.episode = server.EpisodeLog(tmp_path / "ep.env.jsonl", server.env.sim)
    a, b = run(go())
    assert all(r["ok"] for r in a + b if "ok" in r)
    seen = _obj(b[-4], "red_cube")["position"]  # b's last look before its pick
    assert math.dist(seen[:2], LENS) < 0.015
    assert cell.object_state("red_cube").in_tray and cell.held_object("b") is None
    steps = _log_steps(tmp_path / "ep.env.jsonl")
    reset_end = steps[0]["end_step"]
    first = {s["group"]: s for s in reversed(steps[1:])}  # each group's first call
    assert first[0]["tool"] == "pick" and first[1]["tool"] == "get_scene"
    assert first[0]["start_step"] == first[1]["start_step"] == reset_end  # nobody moved before both decided
    waits = [s for s in steps if s["tool"] == "wait"]
    assert waits and all(s["end_step"] - s["start_step"] in (200, 201) for s in waits)


def test_results_do_not_depend_on_when_requests_arrive(cell, tmp_path):
    logs = []
    for i, delay in enumerate([0.0, 0.02]):
        server.env.episode = server.EpisodeLog(tmp_path / f"{i}.env.jsonl", server.env.sim)
        run(_handover(direct, delay))
        logs.append((tmp_path / f"{i}.env.jsonl").read_text())
    assert logs[0] == logs[1]  # every observation, truth, pose frame, start and end step


def test_a_call_waits_for_the_other_group_to_decide(cell, tmp_path):
    async def go():
        await direct("reset_scene", groups=TWO_AGENTS)
        t0 = cell.step_count
        pick = asyncio.create_task(direct("pick", object_name="red_cube", arm="a"))
        await asyncio.sleep(0.05)
        assert cell.step_count == t0 and not pick.done()  # b is deciding: the clock is frozen
        waited = await direct("wait", seconds=0.5, arm="b")  # b's call, issued 50 ms later, starts at t0 too
        assert waited["ok"] and not pick.done()  # b is deciding again: a's pick is frozen mid-motion
        frozen = cell.step_count
        await asyncio.sleep(0.02)
        assert cell.step_count == frozen
        await direct("end_agent", arm="b")
        return t0, await pick

    server.env.episode = server.EpisodeLog(tmp_path / "ep.env.jsonl", server.env.sim)
    t0, picked = run(go())
    assert picked["ok"]
    by_tool = {s["tool"]: s for s in _log_steps(tmp_path / "ep.env.jsonl")}
    assert by_tool["pick"]["start_step"] == by_tool["wait"]["start_step"] == t0
    assert by_tool["wait"]["end_step"] - t0 == 101  # 100 steps, returned at the end of the tick (a still moving)
    assert by_tool["pick"]["end_step"] > by_tool["wait"]["end_step"]


def test_a_group_that_never_calls_keeps_the_clock_frozen_until_it_ends(cell):
    async def go():
        await direct("reset_scene", groups=TWO_AGENTS)
        t0 = cell.step_count
        pick = asyncio.create_task(direct("pick", object_name="red_cube", arm="a"))
        await asyncio.sleep(0.1)
        assert cell.step_count == t0 and not pick.done()
        await direct("end_agent", arm="b")
        out = await pick
        assert out["ok"] and cell.step_count > t0 + 500

    run(go())


def test_wait_lets_exactly_that_much_sim_time_pass(cell, tmp_path):
    async def go():
        await direct("reset_scene")
        return await direct("wait", seconds=2.0, arm="b"), await direct("wait", seconds=-1, arm="a")

    server.env.episode = server.EpisodeLog(tmp_path / "ep.env.jsonl", server.env.sim)
    waited, bad = run(go())
    assert waited["ok"] and "scene" in waited
    step = _log_steps(tmp_path / "ep.env.jsonl")[1]
    assert step["end_step"] - step["start_step"] == 400  # 2 s at 5 ms
    assert bad["error"] == "invalid_args"


def test_run_parallel_moves_both_arms_on_the_same_ticks(cell, tmp_path):
    moves = [{"tool": "move_to", "args": {"x": 0.20, "y": 0.10, "z": 0.08, "arm": "a"}},
             {"tool": "move_to", "args": {"x": 0.36, "y": -0.10, "z": 0.08, "arm": "b"}}]

    async def go():
        await direct("reset_scene")
        together = await direct("run_parallel", calls=moves)
        await direct("reset_scene")
        one_by_one = [await direct(m["tool"], **m["args"]) for m in moves]
        return together, one_by_one

    server.env.episode = log = server.EpisodeLog(tmp_path / "ep.env.jsonl", server.env.sim)
    together, one_by_one = run(go())
    assert together["ok"] and all(r["ok"] for r in one_by_one)
    ra, rb = together["results"]
    assert (ra["arm"], rb["arm"]) == ("a", "b") and ra["start_step"] == rb["start_step"]
    steps = _log_steps(log.path)
    par = steps[1]
    assert par["tool"] == "run_parallel" and [c["start_step"] for c in par["calls"]] == [ra["start_step"]] * 2
    span = par["end_step"] - par["start_step"]
    sequential = steps[4]["end_step"] - steps[3]["start_step"]
    assert span < 0.6 * sequential
    bodies = cell.pose_bodies
    ia, ib = (1 + 7 * bodies.index(n) for n in ("a_gripper", "b_gripper"))
    frames = np.array(par["poses"])
    va = np.linalg.norm(np.diff(frames[:, ia : ia + 3], axis=0), axis=1)
    vb = np.linalg.norm(np.diff(frames[:, ib : ib + 3], axis=0), axis=1)
    both = (va > 1e-4) & (vb > 1e-4)
    assert both.sum() > 0.9 * max((va > 1e-4).sum(), (vb > 1e-4).sum())


def test_rejected_calls_change_nothing(cell, tmp_path):
    async def go():
        await direct("reset_scene", groups=TWO_AGENTS)
        unknown = await direct("pick", object_name="red_cube", arm="c")
        mixed = await direct("run_parallel", calls=[{"tool": "go_home", "args": {"arm": "a"}},
                                                    {"tool": "go_home", "args": {"arm": "b"}}])
        first = asyncio.create_task(direct("go_home", arm="a"))
        await asyncio.sleep(0)
        busy = await direct("park", arm="a")  # a's first call has not returned yet
        await direct("end_agent", arm="b")
        await first
        await direct("end_agent", arm="a")
        ended = await direct("go_home", arm="a")
        scene = await direct("get_scene", arm="a")  # instant calls still work after the end
        return unknown, mixed, busy, ended, scene

    server.env.episode = server.EpisodeLog(tmp_path / "ep.env.jsonl", server.env.sim)
    unknown, mixed, busy, ended, scene = run(go())
    assert [r["error"] for r in (unknown, mixed, busy, ended)] == ["unknown_arm", "invalid_args", "group_busy",
                                                                    "agent_ended"]
    assert all("scene" not in r for r in (unknown, mixed, busy, ended)) and "objects" in scene
    rejected = [s for s in _log_steps(tmp_path / "ep.env.jsonl") if s.get("rejected")]
    assert len(rejected) == 4 and all(s["start_step"] == s["end_step"] for s in rejected)


@pytest.mark.parametrize("arm,target,blocked_by", [
    ("b", (0.50, 0.0, 0.05), "within 0.1 m of arm b's base"),
    ("a", (0.44, 0.18, 0.05), "x=0.44 m is outside the workspace"),
    ("b", (0.10, 0.0, 0.05), "x=0.45 m in arm b's frame is outside the workspace"),
    ("b", (0.44, 0.18, 0.08), None),
])
def test_safety_gate_checks_each_arms_own_frame(cell, arm, target, blocked_by):
    async def go():
        await direct("reset_scene")
        return await direct("move_to", x=target[0], y=target[1], z=target[2], arm=arm)

    out = run(go())
    if blocked_by:
        assert out["error"] == "gate_blocked" and out["blocked"] and blocked_by in out["message"]
    else:
        assert out["ok"]


def test_safety_gate_for_a_single_arm_is_unchanged():
    assert safety.check("move_to", {"x": 0.5, "y": 0.0, "z": 0.05}) == "x=0.5 m is outside the workspace [0.05, 0.33] m"
    assert safety.check("place_at", {"x": 0.05, "y": 0.02}) == "target is within 0.1 m of the arm's base"
    assert safety.check("move_to", {"x": 0.2, "y": 0.0, "z": 0.05}) is None


def test_replay_reproduces_a_cell_episode_with_a_delayed_slip(cell, tmp_path):
    """Two agents, delayed silent failures (applied at a round, settled on the clock), then the harness's look.
    Every placement slips: a's on the shared spot (b finds the cube where it landed, by the tote) and b's in the
    tote."""
    cell.slip, cell.slip_mode = 1.0, "delayed"
    log = tmp_path / "run.env.jsonl"
    server.env.episode = server.EpisodeLog(log, server.env.sim)

    async def go():
        a, b = await _handover(direct)
        return a, b, await direct("get_scene", arm="a")

    a, b, after = run(go())
    server.env.episode = None
    assert all(r["ok"] for r in a + b if "ok" in r)  # every place looked fine
    seen = _obj(b[-4], "red_cube")["position"]  # b's last look before its pick
    assert math.dist(seen[:2], LENS) > 0.1  # a's place slipped after it returned: not on the shared spot
    assert not _obj(after, "red_cube")["in_tray"]  # b's place slipped too: the cube rolled out after
    last = _log_steps(log)[-1]
    assert last["tool"] == "get_scene" and last["start_step"] == last["end_step"]  # instant: no time passed
    trace = tmp_path / "run.jsonl"
    trace.write_text(json.dumps({"kind": "start", "goal": "relay the red cube", "mode": "scripted", "seed": None,
                                 "trace_version": TRACE_VERSION, "episode_log": log.name,
                                 "mujoco": mujoco.__version__}))
    rep = run(replay(trace, render=False))
    assert len(rep.steps) == len(_log_steps(log)) > 10
    assert rep.divergence is None, rep.divergence and rep.divergence.mismatches


class Scripted:
    """A model that answers from a list: ("say", text) or ("tools", [(name, args), ...]) in one message."""

    def __init__(self, replies):
        self.model, self.usage, self.replies, self.seen, self.tools = "scripted", Usage(), replies, [], None

    def chat(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        self.tools = tools or self.tools
        i = self.usage.calls
        self.usage.calls += 1
        kind, payload = self.replies[i] if i < len(self.replies) else ("say", "完成")
        if kind == "say":
            return ChatCompletionMessage(role="assistant", content=str(payload))
        calls = [ChatCompletionMessageFunctionToolCall(id=f"call_{i}_{k}", type="function",
                                                      function=Function(name=n, arguments=json.dumps(a)))
                 for k, (n, a) in enumerate(payload)]
        return ChatCompletionMessage(role="assistant", content=None, tool_calls=calls)


def _harness_run(scene: str, replies, tmp_path):
    llm = Scripted(replies)
    h = Harness(mode="bare", llm=llm, verbose=False, scene=scene, trace_dir=tmp_path)
    res = run(h.run("两只手各动一下", seed=1))
    return llm, res, _log_steps(Path(res.episode_log))


def test_harness_sends_tool_calls_from_one_message_as_one_run_parallel(tmp_path):
    llm, res, steps = _harness_run("cell", [
        ("tools", [("move_to", {"x": 0.20, "y": 0.10, "z": 0.08, "arm": "a"}),
                   ("move_to", {"x": 0.36, "y": -0.10, "z": 0.08, "arm": "b"})]),
        ("say", "完成"),
    ], tmp_path)
    tools = [e for e in res.events if e["kind"] == "tool"]
    assert [e["name"] for e in tools] == ["run_parallel"]
    assert [c["args"]["arm"] for c in tools[0]["args"]["calls"]] == ["a", "b"] and res.tool_calls == 2
    par = steps[tools[0]["step"]]
    assert par["tool"] == "run_parallel" and par["calls"][0]["start_step"] == par["calls"][1]["start_step"]
    replies = [m for m in llm.seen[1] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["call_0_0", "call_0_1"]
    assert all(json.loads(m["content"])["ok"] for m in replies)
    names = [e["name"] for e in res.events if e["kind"] == "harness_call"]
    assert names[-2:] == ["end_agent", "get_scene"]  # the agent ends, then the harness reads the final scene
    assert res.sim_seconds == round(steps[-1]["end_step"] * 0.005, 3) > 0
    offered = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in llm.tools}
    assert {"park", "wait"} <= set(offered) and "arm" in offered["pick"]
    assert not {"run_parallel", "end_agent", "reset_scene"} & set(offered)


def test_harness_keeps_single_arm_calls_sequential_and_its_tools_unchanged(tmp_path):
    llm, res, steps = _harness_run("tabletop", [
        ("tools", [("pick", {"object_name": "red_cube"}), ("place_in_tray", {})]),
        ("say", "完成"),
    ], tmp_path)
    assert [e["name"] for e in res.events if e["kind"] == "tool"] == ["pick", "place_in_tray"]
    assert "end_agent" not in [s["tool"] for s in steps] and "run_parallel" not in [s["tool"] for s in steps]
    offered = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in llm.tools}
    assert not {"park", "wait"} & set(offered) and "arm" not in offered["pick"]
    assert res.sim_seconds > 0
