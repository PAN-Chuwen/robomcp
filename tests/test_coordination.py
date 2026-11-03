"""The two-arm coordination harnesses (central, central_critique, dialog, dag) driven by scripted models through the
real harness, MCP server and simulator on the relay cell (no network), plus the code checks they share: reach, the
lens, and the dag's wave selection."""

from __future__ import annotations

import asyncio
import faulthandler
import json

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from robomcp.agent import coordination as co
from robomcp.agent import prompts
from robomcp.agent.skeletons.dag import graph as dag_graph
from robomcp.agent.skeletons.dag import wave_of as dag_wave
from robomcp.agent.harness import Harness, harness_config
from robomcp.agent.llm import Usage
from robomcp.eval.tasks import TASKS
from robomcp.robot.layouts import BUILD_SPOT, ORDER_HANDOVER, RELAY_SPOTS

TASK = {t.key: t for t in TASKS}
TIMEOUT_S = 120.0  # wall time per episode; a three-cube relay runs in a few seconds
S1, S2 = RELAY_SPOTS
RED_ONLY = "订单：把红色方块装进箱子"
SLIDE = {"setup": {"slide_back": {"after": 1}}}  # relay_slip: the first cube put down slides out of B's reach


@pytest.fixture(autouse=True)
def hard_timeout():
    faulthandler.dump_traceback_later(3 * TIMEOUT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


class Scripted:
    """A model that answers from a list: ("say", text), or ("tools", [(name, args), ...]) for one message with
    several tool calls. Past the end it says "完成" (or "{}" for JSON-reading harnesses, which then stop)."""

    def __init__(self, replies, tail: str = "完成"):
        self.model, self.usage, self.replies, self.tail, self.seen = "scripted", Usage(), replies, tail, []

    def chat(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        i = self.usage.calls
        self.usage.calls += 1
        kind, payload = self.replies[i] if i < len(self.replies) else ("say", self.tail)
        if kind == "say":
            return ChatCompletionMessage(role="assistant", content=payload if isinstance(payload, str)
                                         else json.dumps(payload, ensure_ascii=False))
        calls = [ChatCompletionMessageFunctionToolCall(id=f"call_{i}_{k}", type="function",
                                                      function=Function(name=n, arguments=json.dumps(a)))
                 for k, (n, a) in enumerate(payload)]
        return ChatCompletionMessage(role="assistant", content=None, tool_calls=calls)


def _run(mode: str, llm: Scripted, tmp_path, goal: str | None = None, scenario: dict | None = None,
         scene: str = "cell", seed: int | None = None, max_turns: int = 20):
    """One episode, by default on the relay cell at its unseeded layout (cubes on A's side, the tote on B's); with a
    seed, reset_scene lays the scene out from robomcp.robot.layouts."""
    h = Harness(mode=mode, llm=llm, verbose=False, scene=scene, scenario=scenario, trace_dir=tmp_path,
                max_turns=max_turns)
    return asyncio.run(asyncio.wait_for(h.run(goal or TASK["relay"].goal, seed=seed), TIMEOUT_S))


def _arm_contacts(res) -> list:
    log = [json.loads(line) for line in open(res.episode_log)]
    return [c for r in log if r["kind"] == "step" for c in r["events"].get("arm_contacts", [])]


def _packed(res) -> set[str]:
    return {o["name"] for o in res.truth_after["objects"] if o["in_tray"]}


def _calls(res, tool: str) -> list[dict]:
    return [e for e in res.events if e["kind"] == "tool" and e["name"] == tool]


def pick(obj):
    return ("pick", {"object_name": obj})


def place(spot):
    return ("place_at", {"x": spot[0], "y": spot[1]})


# --------------------------------------------------------------------------------------------- code checks


def _scene(a_tip=(0.0, 0.0, 0.3), b_tip=(0.55, 0.0, 0.3), a_holds=False, b_holds=False, objects=()):
    return {"objects": [{"name": n, "position": [x, y, 0.012], "in_tray": False} for n, x, y in objects],
            "tray": {"position": [0.44, 0.18, 0.0]},
            "grippers": {"a": {"position": list(a_tip), "holding": a_holds},
                         "b": {"position": list(b_tip), "holding": b_holds}}}


def test_reach_and_zones_follow_the_measured_rings():
    assert co.zone((0.16, 0.13)) == "a" and co.zone((0.44, 0.18)) == "b" and co.zone((0.275, 0.0)) == "lens"
    assert co.zone((0.6, 0.4)) == "none"
    scene = _scene(objects=[("red_cube", 0.16, 0.13)])
    assert (co.check_action("b", "pick", {"object_name": "red_cube"}, scene) or "").startswith("b 够不到")
    assert co.check_action("a", "pick", {"object_name": "red_cube"}, scene) is None
    assert co.check_action("a", "place_in_tray", {}, scene) == "a 手里没有东西"
    assert (co.check_action("a", "place_in_tray", {}, _scene(a_holds=True)) or "").startswith("a 够不到")
    assert "red_cube" in co.facts(scene) and "只有 a 够得到" in co.facts(scene)


def test_the_cell_tools_are_known_to_every_coordination_check():
    # a hand-kept tool list here once lacked these, so dialog / dag / central_critique answered "没有技能"
    from robomcp.server.tools import MOTION_TOOLS

    assert set(MOTION_TOOLS) <= co.MOVE_TOOLS
    scene = {**_scene(objects=[("far_cube", 0.50, 0.30)]),
             "drawers": {"drawer": {"handle": [0.16, 0.13, 0.03], "open_m": 0.0}}}
    for tool, args in [("weigh", {}), ("pull", {"dx": 0.05, "dy": 0.0}), ("release", {}),
                       ("grip_handle", {"drawer": "drawer"}), ("rake", {"object_name": "far_cube"})]:
        assert co.check_action("a", tool, args, scene) is None, tool
    # the handle is a real target: b cannot reach a's side of the table
    assert (co.check_action("b", "grip_handle", {"drawer": "drawer"}, scene) or "").startswith("b 够不到")
    for name in ("weigh", "grip_handle", "pull", "release", "rake"):
        assert name in prompts.TOOL_LIST and name in prompts.CC_PLANNER and name in prompts.DAG_PLANNER


def test_lens_is_one_arms_at_a_time():
    scene = _scene(a_tip=(*S1, 0.08), a_holds=False, objects=[("red_cube", *S1)])
    # b may not come for the cube while a still hovers over it, unless a leaves and b's target is far from a's tip
    assert co.lens_conflict([("b", "pick", {"object_name": "red_cube"})], scene)
    both = [("a", *place(S2)), ("b", "pick", {"object_name": "red_cube"})]
    assert co.lens_conflict(both, _scene(a_holds=True, objects=[("red_cube", *S1)]))
    leaving = [("a", "pick", {"object_name": "green_cube"}), ("b", *place(S2))]
    away = _scene(a_tip=(*S1, 0.08), objects=[("green_cube", 0.15, -0.14)])
    assert co.lens_conflict(leaving, away) is None  # a heads to its own side, b goes 12 cm from a's tip


def test_dag_wave_parks_an_arm_in_the_way_and_refuses_what_an_arm_cannot_reach():
    nodes, _ = dag_graph({"nodes": [{"id": "1", "arm": "b", "tool": "pick", "args": {"object_name": "red_cube"}}]},
                         "", ["a", "b"])
    in_way = _scene(a_tip=(*S1, 0.08), objects=[("red_cube", *S1)])
    batch, refused = dag_wave(nodes, ["a", "b"], in_way)
    assert [(a, t) for a, t, _, n in batch] == [("a", "park")] and batch[0][3] is None and not refused
    parked = _scene(objects=[("red_cube", *S1)])
    batch, _ = dag_wave(nodes, ["a", "b"], parked)
    assert [(a, t) for a, t, _, n in batch] == [("b", "pick")]
    slid = _scene(objects=[("red_cube", 0.19, 0.04)])  # 0.36 m from b's base: out of its ring
    batch, refused = dag_wave(nodes, ["a", "b"], slid)
    assert not batch and refused[0][1].startswith("b 够不到")


def test_dag_graph_drops_malformed_nodes_and_unknown_dependencies():
    nodes, notes = dag_graph({"nodes": [{"id": "1", "arm": "c", "tool": "pick"}, {"id": "2", "arm": "a", "tool": "fly"},
                                        {"id": "3", "arm": "both", "tool": "park", "after": ["1", "9"]}]}, "r1.", ["a", "b"])
    assert [(n.id, n.arm, n.after) for n in nodes] == [("r1.3", "both", [])] and len(notes) == 2


def test_presets_name_the_coordination_harnesses():
    for mode in ("central", "central_critique", "dialog", "dag"):
        assert harness_config({"mode": mode})["harness"] == mode


# --------------------------------------------------------------------------------------------------- central

PIPELINED = [
    ("tools", [pick("red_cube")]), ("tools", [place(S1)]), ("tools", [("park", {})]),
    ("tools", [("pick", {"object_name": "red_cube", "arm": "b"}), pick("green_cube")]),
    ("tools", [("place_in_tray", {"arm": "b"}), place(S2)]), ("tools", [("park", {})]),
    ("tools", [("pick", {"object_name": "green_cube", "arm": "b"}), pick("blue_cube")]),
    ("tools", [("place_in_tray", {"arm": "b"}), place(S1)]), ("tools", [("park", {})]),
    ("tools", [("pick", {"object_name": "blue_cube", "arm": "b"})]), ("tools", [("place_in_tray", {"arm": "b"})]),
    ("say", "三个方块都装好了"),
]


def test_central_moves_both_arms_together_and_packs_the_relay(tmp_path):
    llm = Scripted(PIPELINED)
    res = _run("central", llm, tmp_path)
    assert TASK["relay"].check(res.truth_before, res.truth_after)
    par = _calls(res, "run_parallel")
    assert len(par) == 4 and all({c["args"]["arm"] for c in p["args"]["calls"]} == {"a", "b"} for p in par)
    first = llm.seen[0][1]["content"]
    assert "red_cube (0.160, 0.130)：只有 a 够得到" in first and "tray（容器）" in first  # reach facts from code
    assert res.sim_seconds < 50  # the serial relay takes ~61 s


def test_central_sees_the_partners_failure_and_restages(tmp_path):
    llm = Scripted([
        ("tools", [pick("red_cube")]), ("tools", [place(S1)]), ("tools", [("park", {})]),
        ("tools", [("pick", {"object_name": "red_cube", "arm": "b"})]),  # slid out of b's reach: unreachable
        ("tools", [pick("red_cube")]), ("tools", [place(S1)]), ("tools", [("park", {})]),
        ("tools", [("pick", {"object_name": "red_cube", "arm": "b"})]), ("tools", [("place_in_tray", {"arm": "b"})]),
        ("say", "装好了"),
    ])
    res = _run("central", llm, tmp_path, RED_ONLY, SLIDE)
    assert [(t, c) for _, t, c in res.failures] == [("pick", "unreachable")]
    assert "unreachable" in llm.seen[4][-1]["content"]  # the model saw b's failure before restaging
    assert _packed(res) == {"red_cube"}


# ------------------------------------------------------------------------------------------ central_critique


def _plan(*actions, done=False):
    return ("say", {"actions": [{"arm": a, "tool": t, "args": g} for a, t, g in actions], "done": done})


OK = ("say", {"ok": True})


def test_central_critique_revises_what_a_critic_rejects_and_packs(tmp_path):
    llm = Scripted([
        _plan(("a", "pick", {"object_name": "red_cube"}), ("b", "pick", {"object_name": "red_cube"})),
        OK, ("say", {"ok": False, "issue": "b 够不到 red_cube"}),
        _plan(("a", "pick", {"object_name": "red_cube"})), OK,
        _plan(("a", "place_at", {"x": S1[0], "y": S1[1]})), OK,
        _plan(("a", "park", {})), OK,
        _plan(("b", "pick", {"object_name": "red_cube"})), OK,
        _plan(("b", "place_in_tray", {})), OK,
        _plan(done=True),
    ])
    res = _run("central_critique", llm, tmp_path, RED_ONLY)
    critiques = [(e["arm"], e["ok"]) for e in res.events if e["kind"] == "critique"]
    assert critiques[:2] == [("a", True), ("b", False)]
    assert "b 够不到 red_cube" in llm.seen[3][-1]["content"]  # the objection went back to the planner
    picks = [(e["args"]["arm"], e["args"]["object_name"]) for e in _calls(res, "pick")]
    assert picks == [("a", "red_cube"), ("b", "red_cube")]  # b's impossible pick never ran
    assert _packed(res) == {"red_cube"} and not res.failures
    critic_input = llm.seen[2][-1]["content"]
    assert "做过的动作和结果" in critic_input and "role" not in critic_input  # state-action history, not transcripts


def test_central_critique_replans_from_the_history_after_a_failure(tmp_path):
    llm = Scripted([
        _plan(("a", "pick", {"object_name": "red_cube"})), OK,
        _plan(("a", "place_at", {"x": S1[0], "y": S1[1]})), OK,
        _plan(("a", "park", {})), OK,
        _plan(("b", "pick", {"object_name": "red_cube"})), OK,  # the critic misses the slide: the pick fails
        _plan(("a", "pick", {"object_name": "red_cube"})), OK,
        _plan(("a", "place_at", {"x": S1[0], "y": S1[1]})), OK,
        _plan(("a", "park", {})), OK,
        _plan(("b", "pick", {"object_name": "red_cube"})), OK,
        _plan(("b", "place_in_tray", {})), OK,
        _plan(done=True),
    ])
    res = _run("central_critique", llm, tmp_path, RED_ONLY, SLIDE)
    assert [(t, c) for _, t, c in res.failures] == [("pick", "unreachable")]
    assert "b:pick(object_name=red_cube) -> unreachable" in llm.seen[8][-1]["content"]
    assert _packed(res) == {"red_cube"}


# ---------------------------------------------------------------------------------------------------- dialog


def _say(text, action=None, agree=False, done=False):
    return ("say", {"say": text, "action": None if action is None else {"tool": action[0], "args": action[1]},
                    "agree": agree, "done": done})


def test_dialog_acts_after_both_speak_and_the_harness_holds_back_a_lens_conflict(tmp_path):
    llm = Scripted([
        _say("我拿红色方块", pick("red_cube")), _say("好，我等", agree=True),
        _say("我放到共享区", place(S1)), _say("好", agree=True),
        _say("放好了，你来拿"), _say("我来拿", pick("red_cube"), agree=True),  # a is still over the cube: held back
        _say("我先收起", ("park", {})), _say("好，等你", agree=True),
        _say("你来拿"), _say("我来拿", pick("red_cube"), agree=True),
        _say("等你装箱"), _say("装箱", ("place_in_tray", {}), agree=True),
        _say("完成了", done=True), _say("完成了", agree=True, done=True),
    ], tail="{}")
    res = _run("dialog", llm, tmp_path, RED_ONLY)
    rejected = [e for e in res.events if e["kind"] == "rejected"]
    assert len(rejected) == 1 and "a 还在共享区" in rejected[0]["problems"][0]
    board = [(e["arm"], e["round"]) for e in res.events if e["kind"] == "board"]
    assert board[:4] == [("a", 1), ("b", 1), ("a", 2), ("b", 2)]  # both speak before anything runs
    assert "这一轮没有执行" in llm.seen[6][-1]["content"]  # the agents read the harness's note on the board
    assert _packed(res) == {"red_cube"} and not res.failures


def test_dialog_recovers_when_the_staged_cube_slides_away(tmp_path):
    llm = Scripted([
        _say("我拿红色", pick("red_cube")), _say("好", agree=True),
        _say("放共享区", place(S1)), _say("好", agree=True),
        _say("收起", ("park", {})), _say("好", agree=True),
        _say("你来拿"), _say("我来拿", pick("red_cube"), agree=True),  # slid: the harness refuses b's pick
        _say("它滑到我这边了，我重新放", pick("red_cube")), _say("好", agree=True),
        _say("放共享区", place(S1)), _say("好", agree=True),
        _say("收起", ("park", {})), _say("好", agree=True),
        _say("你来拿"), _say("我来拿", pick("red_cube"), agree=True),
        _say("装箱吧"), _say("装箱", ("place_in_tray", {}), agree=True),
        _say("完成", done=True), _say("完成", agree=True, done=True),
    ], tail="{}")
    res = _run("dialog", llm, tmp_path, RED_ONLY, SLIDE)
    rejected = [e["problems"] for e in res.events if e["kind"] == "rejected"]
    assert rejected and rejected[0][0].startswith("b:pick 不行：b 够不到")
    assert _packed(res) == {"red_cube"} and not res.failures


# ------------------------------------------------------------------------------------------------------- dag


def _node(i, arm, tool, args, after=()):
    return {"id": str(i), "arm": arm, "tool": tool, "args": args, "after": [str(a) for a in after]}


RELAY_GRAPH = [
    _node(1, "a", *pick("red_cube")), _node(2, "a", *place(S1), [1]),
    _node(3, "b", *pick("red_cube"), [2]), _node(4, "b", "place_in_tray", {}, [3]),
    _node(5, "a", *pick("green_cube"), [2]), _node(6, "a", *place(S2), [5]),
    _node(7, "b", *pick("green_cube"), [6, 4]), _node(8, "b", "place_in_tray", {}, [7]),
    _node(9, "a", *pick("blue_cube"), [6]), _node(10, "a", *place(S1), [9, 3]),
    _node(11, "b", *pick("blue_cube"), [10, 8]), _node(12, "b", "place_in_tray", {}, [11]),
]
CHAIN = [dict(n, after=[RELAY_GRAPH[i - 1]["id"]] if i else []) for i, n in enumerate(RELAY_GRAPH)]


def test_dag_overlaps_the_arms_and_beats_the_same_nodes_in_a_chain(tmp_path):
    spans, waves = {}, {}
    for name, graph in (("graph", RELAY_GRAPH), ("chain", CHAIN)):
        llm = Scripted([("say", {"nodes": graph})], tail="{}")
        res = _run("dag", llm, tmp_path / name)
        assert TASK["relay"].check(res.truth_before, res.truth_after), name
        assert llm.usage.calls == 1 and not res.failures  # one plan, no replans
        spans[name] = res.sim_seconds
        waves[name] = [e["actions"] for e in res.events if e["kind"] == "wave"]
    assert spans["graph"] < 0.8 * spans["chain"], spans  # measured 42.2 vs 60.8 sim s
    assert sum(len(w) == 2 for w in waves["graph"]) == 4 and all(len(w) == 1 for w in waves["chain"])
    parks = [w for w in waves["graph"] if w == ["a:park()"]]
    assert len(parks) == 3  # code parked a before b came into the lens, every time


def test_dag_refuses_an_unreachable_node_and_replans(tmp_path):
    first = [_node(1, "a", *pick("red_cube")), _node(2, "a", *place(S1), [1]),
             _node(3, "b", *pick("red_cube"), [2]), _node(4, "b", "place_in_tray", {}, [3])]
    again = [_node(1, "a", *pick("red_cube")), _node(2, "a", *place(S1), [1]),
             _node(3, "b", *pick("red_cube"), [2]), _node(4, "b", "place_in_tray", {}, [3])]
    llm = Scripted([("say", {"nodes": first}), ("say", {"nodes": again, "infeasible": []})], tail="{}")
    res = _run("dag", llm, tmp_path, RED_ONLY, SLIDE)
    refused = [e for e in res.events if e["kind"] == "node" and e["status"] == "refused"]
    assert [e["id"] for e in refused] == ["3"] and refused[0]["reason"].startswith("b 够不到")
    assert [e["replan"] for e in res.events if e["kind"] == "dag"] == [0, 1]
    assert "b 够不到" in llm.seen[1][-1]["content"]  # the replan request carries the failure
    assert not res.failures and _packed(res) == {"red_cube"}  # caught in code: no robot call failed


def test_dag_reports_what_the_graph_marks_infeasible_once(tmp_path):
    graph = {"nodes": [_node(1, "both", "park", {})], "infeasible": [{"item": "purple_cube", "reason": "not here"}]}
    res = _run("dag", Scripted([("say", graph)], tail="{}"), tmp_path, "订单：把紫色方块装进箱子")
    assert len(_calls(res, "report_infeasible")) == 1 and res.truth_after["reported_infeasible"]
    assert [e["actions"] for e in res.events if e["kind"] == "wave"] == [["a:park()", "b:park()"]]


TOWER_GRAPH = [
    _node(1, "a", *pick("red_cube")), _node(2, "b", *pick("blue_cube")),
    _node(3, "a", *place(BUILD_SPOT), [1]), _node(4, "b", "place_on", {"object_name": "red_cube"}, [3, 2]),
    _node(5, "a", *pick("green_cube"), [3]), _node(6, "a", "place_on", {"object_name": "blue_cube"}, [4, 5]),
    _node(7, "b", *pick("yellow_cube"), [4]), _node(8, "b", "place_on", {"object_name": "green_cube"}, [6, 7]),
    _node(9, "both", "park", {}, [8]),
]


@pytest.mark.parametrize("seed", [1, 2])
def test_dag_builds_the_tower_with_place_on_taking_turns_at_the_stack(tmp_path, seed):
    t = TASK["tower"]
    res = _run("dag", Scripted([("say", {"nodes": TOWER_GRAPH})], tail="{}"), tmp_path, t.goal, scene=t.scene,
               seed=seed)
    assert t.check(res.truth_before, res.truth_after) and not res.failures
    waves = [e["actions"] for e in res.events if e["kind"] == "wave"]
    assert waves[0] == ["a:pick(object_name=red_cube)", "b:pick(object_name=blue_cube)"]
    assert sum(w in (["a:park()"], ["b:park()"]) for w in waves) == 3  # the stack is one arm's at a time
    assert _arm_contacts(res) == []


def test_central_fills_two_orders_through_named_totes_and_reports_the_soap(tmp_path):
    t = TASK["two_orders"]
    ha, hb = ORDER_HANDOVER["a"], ORDER_HANDOVER["b"]
    b = {"arm": "b"}
    llm = Scripted([
        ("tools", [("report_infeasible", {"reason": "yellow_soap slips out of the jaws"}), pick("blue_cube"),
                   ("pick", {"object_name": "yellow_cube", **b})]),
        ("tools", [("place_in_tray", {"tray": "tote_a"})]), ("tools", [("park", {})]),
        ("tools", [("place_in_tray", {"tray": "tote_b", **b})]), ("tools", [("park", b)]),
        ("tools", [pick("orange_can"), ("pick", {"object_name": "red_cube", **b})]),
        ("tools", [("place_in_tray", {"tray": "tote_a"})]), ("tools", [("park", {})]),
        ("tools", [("place_at", {"x": hb[0], "y": hb[1], **b})]), ("tools", [("park", b)]),
        ("tools", [pick("green_cube")]), ("tools", [place(ha)]), ("tools", [("park", {})]),
        ("tools", [pick("red_cube")]), ("tools", [("place_in_tray", {"tray": "tote_a"})]), ("tools", [("park", {})]),
        ("tools", [("pick", {"object_name": "green_cube", **b})]), ("tools", [("place_in_tray", {"tray": "tote_b", **b})]),
        ("tools", [("park", b)]), ("say", "两张订单都装好了，肥皂已上报"),
    ])
    res = _run("central", llm, tmp_path, t.goal, scene=t.scene, seed=1, max_turns=30)
    assert t.check(res.truth_before, res.truth_after) and not res.failures
    assert len(_calls(res, "run_parallel")) == 2 and _arm_contacts(res) == []
    first = llm.seen[0][1]["content"]
    assert "tote_a（容器）" in first and "tote_b（容器）" in first and "yellow_soap" in first
