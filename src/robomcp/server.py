"""MCP server exposing the SO-101 tabletop simulation as robot tools.

A scene has one arm ("a") or several ("a", "b", ...). Every skill tool takes `arm` ("a" by default). Agents are
grouped by the arms they control (`reset_scene(groups=...)`; by default one group holds every arm), and every call
belongs to the group of its arm.

Lockstep clock (scenes with several arms)
-----------------------------------------
A skill takes seconds of simulated time and milliseconds of wall time; a model takes seconds of wall time to
decide. If physics ran whenever a request arrived, two arms would never move together and every result would
depend on network and model latency. So time is owned by `Clock`:

- A group is *deciding* while it has no call queued or in flight and has not ended (`end_agent`). Right after
  `reset_scene` every group is deciding.
- A request is queued, not run. A *round* happens only when no group is deciding: the queued requests (at most
  one per group) are taken in group order at the current step. Instant tools (get_scene, report_infeasible,
  end_agent) answer at once; skills, `wait` and `run_parallel` start jobs on the simulator's lockstep scheduler
  (`TabletopSim.start`). Delayed failures are applied once at the start of a round (`settle_pending`), and the
  object they move settles as a job on the same clock.
- Physics advances only when no group is deciding and some call is in flight, one tick for every running job,
  and stops at the first tick a call finishes; that call's group is deciding again, so the clock is frozen until
  its next request.

Why this is deterministic: the state when the clock stops is a function of the jobs that ran, the jobs are the
ones started in rounds, and a round holds each group's next call in its own sequence, taken in group order, at
a step where nothing moves. By induction over rounds, every call's start step, the order in which perception
(and its noise RNG) is read, and the order of the episode log depend only on each group's sequence of calls,
never on when a request arrived; wall time only decides how long a round waits. The price: an instant call
also waits until every other live group has decided (a group that never calls freezes everyone until it calls
`end_agent`). The protocol this needs: a group sends its next call only after the previous one returned (a
second one gets `group_busy`), and after `end_agent` only instant calls (`agent_ended` otherwise); their results
are deterministic once every group has ended. `run_parallel` starts several skills of one group at the same step;
that is how a central agent's parallel tool calls run together without relying on two requests arriving at once.

Transport: the MCP SDK (v2) runs every incoming request in its own task, on the event loop's thread, so several
requests on one session are served concurrently and a tool coroutine waiting on the clock does not block the
others. Over stdio a server has exactly one session, so agents sharing a cell share one client and issue
concurrent `call_tool`s; the JSON-RPC ids keep the replies apart (tests/test_multi_arm_server.py).

Scenes with one arm keep their synchronous path: one group, nothing to wait for, so each call runs to completion
with the simulator's synchronous methods, stepping physics exactly as it always has (old episode logs replay).

Server-level failure codes, besides SkillError's: gate_blocked (safety gate), invalid_args, group_busy,
agent_ended. Rejected calls (`rejected: true` in the log) change nothing and carry no scene.

Cell skills (place_on, weigh, grip_handle, pull, release, rake; place_in_tray's `tray`) are tools in every scene and
run through the clock like pick; the harness offers them to the model only in scenes with several arms, so a
single-arm tool list (and its episode logs) stay as they were. weigh answers `grams` as well as the message.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import mujoco
from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as PILImage
from pydantic import Field

from robomcp import safety
from robomcp.layouts import scene_layout
from robomcp.sim import MODEL_DIR, POSE_EVERY, Job, SkillError, TabletopSim

OUT_DIR = Path(__file__).resolve().parents[2] / "out"

server = MCPServer(
    name="robomcp",
    instructions=(
        "Controls SO-101 robot arms on a tabletop (MuJoCo simulation). "
        "Coordinates are metres in the world frame: +x forward from arm a, +y to its left, z up; "
        "the table surface is z=0. Call get_scene before acting and again after each skill to verify "
        "the result. Prefer pick + place_in_tray over raw move_to. With several arms, skills take `arm`, and "
        "simulated time only passes while every agent has a call running: thinking costs no time."
    ),
)
sim = TabletopSim()
# Tools are async on purpose: they then run on the event-loop (main) thread, which owns
# MuJoCo's OpenGL context. Sync tools would run in worker threads and rendering would hang.


ENV_SOURCES = ["sim.py", "server.py", "safety.py", "perception.py"]  # code that decides what the environment does


def _digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def environment_fingerprint() -> dict:
    """What a replay must match to reproduce an episode: model files, environment code, physics engine."""
    pkg = Path(__file__).parent
    return {"model": _digest(sorted(p for p in MODEL_DIR.rglob("*") if p.is_file())),
            "code": _digest([pkg / f for f in ENV_SOURCES]), "mujoco": mujoco.__version__}


class EpisodeLog:
    """The environment's own record of an episode: every tool call with what the agent saw and the truth.

    Written by the environment, not the agent, so scoring and replay never depend on the agent's account,
    and an external agent cannot leak or fake ground truth.
    """

    def __init__(self, path: Path) -> None:
        self.path, self.steps = path, 0
        path.parent.mkdir(parents=True, exist_ok=True)
        sim.track_poses()
        self._write({"kind": "episode", "scene": sim.scene, "setup": sim.setup, "coworker_after": sim.coworker_after,
                     "slip": sim.slip, "slip_mode": sim.slip_mode,
                     "perception": sim.perception.name, "perception_config": sim.perception.describe(),
                     "mujoco": mujoco.__version__,
                     "fingerprint": environment_fingerprint(), "pose_bodies": sim.pose_bodies,
                     "pose_hz": round(1 / (POSE_EVERY * sim.model.opt.timestep)),
                     "arms": list(sim.arms), "timestep": sim.model.opt.timestep}, mode="w")

    def _write(self, record: dict, mode: str = "a") -> None:
        with self.path.open(mode) as f:  # one line per call, flushed, so a crashed episode keeps its steps
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def step(self, tool: str, args: dict, observation: object, **meta: Any) -> None:
        """meta: arm, group (index into the reset's groups; None for scene-wide tools), start_step / end_step (the
        shared clock when the call started and returned), `calls` (run_parallel: each sub-call's arm and steps),
        `rejected` (refused before anything ran). With several arms, `poses` and `events` cover everything since
        the previous record, whichever arm moved."""
        if not isinstance(observation, (dict, list, str, int, float, bool, type(None))):
            observation = f"<{type(observation).__name__}>"  # images are not logged
        # poses: the motion this call produced, for the 3D replay ([t, 7 numbers per pose_bodies entry] per frame);
        # events: ground-truth contacts, IK residual and joint tracking error during the call (sim.take_events)
        self._write({"kind": "step", "step": self.steps, "tool": tool, "args": args,
                     **{k: v for k, v in meta.items() if v is not None},
                     "observation": observation, "truth": sim.truth(), "poses": sim.take_pose_frames(),
                     "events": sim.take_events()})
        self.steps += 1


_log_path = os.environ.get("ROBOMCP_EPISODE_LOG")
episode: EpisodeLog | None = EpisodeLog(Path(_log_path)) if _log_path else None


def _record(tool: str, args: dict, out: object, **meta: Any) -> None:
    if episode:
        episode.step(tool, json.loads(json.dumps(args)),
                     json.loads(json.dumps(out)) if isinstance(out, dict) else out, **meta)


def _result(ok: bool, message: str, error: str | None = None) -> dict:
    """`error` is a failure code (see SkillError, plus gate_blocked) when ok is false."""
    return {"ok": ok, "message": message, "error": error, "scene": sim.observe()}


# Skill tools → (simulator skill, the tool arguments it takes, in order). `park` is the look pose: arm upright.
SKILLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "pick": ("pick", ("object_name",)), "place_in_tray": ("place_in_tray", ()), "place_at": ("place", ("x", "y")),
    "move_to": ("move_to", ("x", "y", "z")), "set_gripper": ("set_gripper", ("open",)), "go_home": ("go_home", ()),
    "park": ("look_pose", ()),
    "place_on": ("place_on", ("object_name",)), "weigh": ("weigh", ()), "grip_handle": ("grip_handle", ("drawer",)),
    "pull": ("pull", ("dx", "dy")), "release": ("release", ()), "rake": ("rake", ("object_name",)),
}
# Optional tool arguments, passed to the skill by keyword only when given (absent from the args otherwise, so a
# single-arm place_in_tray logs and replays exactly as before `tray` existed).
OPTIONAL: dict[str, tuple[str, ...]] = {"place_in_tray": ("tray",)}
INSTANT = {"get_scene", "report_infeasible"}  # answer at the current step; time does not pass
MAX_WAIT_S = 60.0


def _skill_args(tool: str, args: dict) -> tuple[tuple, dict]:
    """Positional and keyword arguments of the simulator skill behind `tool`."""
    return (tuple(args[k] for k in SKILLS[tool][1]),
            {k: args[k] for k in OPTIONAL.get(tool, ()) if args.get(k) is not None})


def _value(tool: str, result: Any) -> dict:
    """What a finished skill reports besides ok / message / error: weigh's reading."""
    return {"grams": result} if tool == "weigh" and isinstance(result, (int, float)) else {}


def _gate(tool: str, args: dict) -> str | None:
    """The safety gate in the frame of the arm that would move."""
    arm = sim.arms[args.get("arm", "a")]
    return safety.check(tool, {k: args[k] for k in SKILLS[tool][1]}, base=(float(arm.base[0]), float(arm.base[1])),
                        yaw=arm.yaw, arm=arm.key)


def _blocked(reason: str) -> dict:
    return {**_result(False, f"blocked by safety gate: {reason}", "gate_blocked"), "blocked": True}


def _status(tool: str, result: Any) -> dict:
    """ok / message / error (+ weigh's grams) of a skill that returned `result`."""
    ok = result is not False
    value = _value(tool, result)
    message = f"weighed {value['grams']} g" if value else "done" if ok else "skill finished but the check failed"
    return {"ok": ok, "message": message, "error": None, **value}


def _job_status(tool: str, job: Job) -> dict:
    """ok / message / error of a finished job (no scene: observing reads perception, which may draw noise)."""
    if job.error is not None:
        return {"ok": False, "message": str(job.error), "error": job.error.code}
    return _status(tool, job.result)


def _combine(subs: list[dict]) -> dict:
    """run_parallel's answer: each sub-call's outcome and the scene once, after the last one finished."""
    results = [{k: s[k] for k in ("tool", "arm", "ok", "message", "error", "grams", "start_step", "end_step")
                if k in s} for s in subs]
    failed = next((r for r in results if not r["ok"]), None)
    return {"ok": failed is None, "message": "; ".join(f"{r['arm']} {r['tool']}: {r['message']}" for r in results),
            "error": failed["error"] if failed else None, "results": results, "scene": sim.observe()}


@dataclass
class Call:
    """One tool call of a group, from the request to its result."""

    tool: str
    args: dict
    arm: str
    group: int
    future: asyncio.Future | None = None
    start_step: int = 0
    jobs: list[Job] = field(default_factory=list)
    subs: list[dict] = field(default_factory=list)  # skills: one entry per skill (run_parallel: several)


class Clock:
    """Groups of arms, their calls, and when physics may advance (see the module docstring)."""

    def __init__(self) -> None:
        self.configure(None)

    def configure(self, groups: list[list[str]] | None) -> None:
        """Groups for the episode: each arm in exactly one group (ValueError otherwise, changing nothing). Calls
        still queued or running get a `reset` failure and are not logged."""
        groups = [list(g) for g in groups] if groups else [list(sim.arms)]
        flat = [a for g in groups for a in g]
        if sorted(flat) != sorted(sim.arms) or any(not g for g in groups):
            raise ValueError(f"groups must split the arms {sorted(sim.arms)} into non-empty groups, got {groups}")
        for call in [*getattr(self, "queued", {}).values(), *(c for c in getattr(self, "busy", []) if c)]:
            if call.future and not call.future.done() and not call.future.get_loop().is_closed():
                call.future.set_result({"ok": False, "message": "the scene was reset", "error": "reset"})
        self.groups = groups
        self.group_of = {a: i for i, g in enumerate(groups) for a in g}
        self.ended = [False] * len(groups)
        self.busy: list[Call | None] = [None] * len(groups)  # the call in flight per group
        self.queued: dict[int, Call] = {}  # requests waiting for the next round, by group

    def deciding(self, g: int) -> bool:
        return not self.ended[g] and self.busy[g] is None and g not in self.queued

    def end_group(self, g: int) -> None:
        """End a group without a logged call (replay: a log that stops before the group's end_agent)."""
        self.ended[g] = True
        self._pump()

    # ------------------------------------------------------------- requests

    def _reject(self, tool: str, args: dict) -> tuple[str, str] | None:
        subs = args.get("calls") if tool == "run_parallel" else [{"tool": tool, "args": args}]
        if not isinstance(subs, list) or not subs:
            return "invalid_args", "run_parallel needs a non-empty list of calls"
        arms = []
        for sub in subs:
            if not isinstance(sub, dict) or not isinstance(sub.get("args", {}), dict):
                return "invalid_args", f"a call must be {{tool, args}}, got {sub!r}"
            sub_args = sub.get("args", {})
            arm = sub_args.get("arm", "a")
            if arm not in sim.arms:
                return "unknown_arm", f"unknown arm {arm!r}, arms: {sorted(sim.arms)}"
            arms.append(arm)
            if tool == "run_parallel":
                if sub.get("tool") not in SKILLS:
                    return "invalid_args", f"run_parallel runs skills ({', '.join(SKILLS)}), not {sub.get('tool')!r}"
                missing = [k for k in SKILLS[sub["tool"]][1] if k not in sub_args]
                if missing:
                    return "invalid_args", f"{sub['tool']} needs {', '.join(missing)}"
        if len({self.group_of[a] for a in arms}) > 1:
            return "invalid_args", "run_parallel calls must all be for arms of one agent"
        if tool == "wait" and not (isinstance(args.get("seconds"), (int, float))
                                   and math.isfinite(args["seconds"]) and 0 <= args["seconds"] <= MAX_WAIT_S):
            return "invalid_args", f"seconds must be between 0 and {MAX_WAIT_S}"
        g = self.group_of[arms[0]]
        if self.ended[g] and tool not in INSTANT and tool != "end_agent":
            return "agent_ended", f"the agent controlling arm {arms[0]} has ended; only get_scene still works"
        if self.busy[g] is not None or g in self.queued:
            return "group_busy", f"the agent controlling arm {arms[0]} already has a call running; one at a time"
        return None

    async def call(self, tool: str, args: dict) -> dict:
        """Run one tool call of a group: queue it, let the clock run, return its result."""
        if set(self.group_of) != set(sim.arms):  # the simulator was swapped (tests, replay) without a reset
            self.configure(None)
        arm = (args["calls"][0].get("args", {}).get("arm", "a") if tool == "run_parallel" and args.get("calls")
               and isinstance(args["calls"][0], dict) else args.get("arm", "a"))
        if (why := self._reject(tool, args)) is not None:
            out = {"ok": False, "message": why[1], "error": why[0]}
            _record(tool, args, out, arm=arm, group=self.group_of.get(arm), start_step=sim.step_count,
                    end_step=sim.step_count, rejected=True)
            return out
        call = Call(tool, args, arm, self.group_of[arm])
        if len(sim.arms) == 1:
            return self._run_alone(call)
        call.future = asyncio.get_running_loop().create_future()
        self.queued[call.group] = call
        self._pump()
        return await call.future

    # ---------------------------------------------------------- several arms

    def _pump(self) -> None:
        """Run rounds and ticks until some live group is deciding (or nothing is left to do)."""
        while not any(self.deciding(g) for g in range(len(self.groups))):
            if self.queued:
                self._round()
            elif any(self.busy):
                self._tick()
            else:
                return

    def _round(self) -> None:
        sim.settle_pending()
        for g in sorted(self.queued):
            call = self.queued.pop(g)
            call.start_step = sim.step_count
            self._begin(call)

    def _begin(self, call: Call) -> None:
        if call.tool == "get_scene":
            return self._finish(call, sim.observe())
        if call.tool == "report_infeasible":
            sim.reported_infeasible = call.args["reason"]
            return self._finish(call, _result(True, "reported"))
        if call.tool == "end_agent":
            self.ended[call.group] = True
            return self._finish(call, {"ok": True, "message": "ended", "error": None})
        if call.tool == "wait":
            steps = round(call.args["seconds"] / sim.model.opt.timestep)
            call.jobs = [sim.start_world("wait", TabletopSim._settle_steps(steps))]
        else:
            subs = call.args["calls"] if call.tool == "run_parallel" else [{"tool": call.tool, "args": call.args}]
            for sub in subs:
                tool, args = sub["tool"], sub.get("args", {})
                entry: dict = {"tool": tool, "args": args, "arm": args.get("arm", "a"), "start_step": call.start_step,
                               "end_step": call.start_step, "job": None}
                reason = _gate(tool, args) if tool in safety.GATED_TOOLS else None
                if reason:
                    entry.update(ok=False, message=f"blocked by safety gate: {reason}", error="gate_blocked",
                                 blocked=True)
                else:
                    try:
                        pos, kw = _skill_args(tool, args)
                        entry["job"] = sim.start(entry["arm"], SKILLS[tool][0], *pos, **kw)
                        call.jobs.append(entry["job"])
                    except SkillError as e:  # arm_busy: two calls in one run_parallel for the same arm
                        entry.update(ok=False, message=str(e), error=e.code)
                call.subs.append(entry)
        if call.jobs:
            self.busy[call.group] = call
        else:
            self._finish(call, self._outcome(call))

    def _tick(self) -> None:
        sim.advance(until="any")
        for g, call in enumerate(self.busy):
            if call is not None and all(j.done for j in call.jobs):
                self.busy[g] = None
                self._finish(call, self._outcome(call))

    def _outcome(self, call: Call) -> dict:
        if call.tool == "wait":
            return _result(True, f"waited {call.args['seconds']} s")
        for s in call.subs:
            if s["job"] is not None:
                job = s["job"]
                s["end_step"] = job.end_step
                s.update(_job_status(s["tool"], job))
        if call.tool == "run_parallel":
            return _combine(call.subs)
        s = call.subs[0]
        out = {**_result(s["ok"], s["message"], s["error"]), **({"grams": s["grams"]} if "grams" in s else {})}
        return {**out, "blocked": True} if s.get("blocked") else out

    def _finish(self, call: Call, out: dict) -> None:
        calls = ([{k: s[k] for k in ("tool", "args", "arm", "start_step", "end_step")} for s in call.subs]
                 if call.tool == "run_parallel" else None)
        _record(call.tool, call.args, out, arm=call.arm, group=call.group, start_step=call.start_step,
                end_step=sim.step_count, calls=calls)
        if call.future is not None and not call.future.done():
            call.future.set_result(out)

    # ------------------------------------------------------------- one arm

    def _run_alone(self, call: Call) -> dict:
        """One arm, one group: run the call to completion with the synchronous skills, exactly as before the clock
        existed (same physics steps, same pose-frame cadence)."""
        call.start_step = sim.step_count
        t, args = call.tool, call.args
        if t == "get_scene":
            sim.settle_pending()
            if sim.perception.name != "oracle":
                sim.look_pose()
            out = sim.observe()
        elif t == "report_infeasible":
            sim.settle_pending()
            sim.reported_infeasible = args["reason"]
            out = _result(True, "reported")
        elif t == "end_agent":
            self.ended[0] = True
            out = {"ok": True, "message": "ended", "error": None}
        elif t == "wait":
            sim.settle_pending()
            sim._settle(round(args["seconds"] / sim.model.opt.timestep))
            out = _result(True, f"waited {args['seconds']} s")
        elif t == "run_parallel":  # one arm does one thing at a time
            for sub in args["calls"]:
                start = sim.step_count
                r = self._skill_alone(sub["tool"], sub.get("args", {}))
                call.subs.append({"tool": sub["tool"], "args": sub.get("args", {}), "arm": call.arm,
                                  "start_step": start, "end_step": sim.step_count, **r})
            out = _combine(call.subs)
        else:
            out = self._skill_alone(t, args)
        self._finish(call, out)
        return out

    @staticmethod
    def _skill_alone(tool: str, args: dict) -> dict:
        reason = _gate(tool, args) if tool in safety.GATED_TOOLS else None
        if reason:
            sim.settle_pending()
            return _blocked(reason)
        sim.settle_pending()
        pos, kw = _skill_args(tool, args)
        try:
            out = getattr(sim, SKILLS[tool][0])(*pos, arm=args.get("arm", "a"), **kw)
        except SkillError as e:
            return _result(False, str(e), e.code)
        st = _status(tool, out)
        return {**_result(st["ok"], st["message"]), **_value(tool, out)}


clock = Clock()

ARM_DOC = ("Which arm: 'a', 'b', ... (scenes with one arm only have 'a'). For tools that move nothing it names "
           "the calling agent: any arm it controls.")
Arm = Annotated[str, Field(description=ARM_DOC)]


@server.tool()
async def get_scene(arm: Arm = "a") -> dict:
    """Perceived object positions, whether each object is in the tray, its horizontal distance to the tray, tray position, and gripper state (holding: whether the gripper is closed on something). With a camera, the arm first rises out of the camera's view; objects the camera cannot see are not listed."""
    return await clock.call("get_scene", {"arm": arm})


@server.tool()
async def look(camera: str = "overview") -> Image:
    """Render the scene. camera: 'overview' (angled view) or 'top' (bird's-eye)."""
    start = sim.step_count
    if len(sim.arms) == 1:
        sim.settle_pending()
    out = Image(data=sim.render_png(None if camera == "overview" else camera), format="png")
    _record("look", {"camera": camera}, out, start_step=start, end_step=sim.step_count)
    return out


@server.tool()
async def pick(object_name: str, arm: Arm = "a") -> dict:
    """Grasp an object (on the table or in the tray) with a top-down grasp and lift it. Fails if already holding something."""
    return await clock.call("pick", {"object_name": object_name, "arm": arm})


TRAY_DOC = ("Scenes with several trays or totes: which one, by name (get_scene lists `trays`); empty: the "
            "scene's first tray.")


@server.tool()
async def place_in_tray(arm: Arm = "a", tray: Annotated[str, Field(description=TRAY_DOC)] = "") -> dict:
    """Put the held object into the tray and release it."""
    # A plain string (no null in the schema, which some function-calling APIs reject); "" is left out of the args.
    return await clock.call("place_in_tray", {"arm": arm, "tray": tray} if tray else {"arm": arm})


@server.tool()
async def place_at(x: float, y: float, arm: Arm = "a") -> dict:
    """Put the held object down on the table at (x, y) and release it."""
    return await clock.call("place_at", {"x": x, "y": y, "arm": arm})


@server.tool()
async def move_to(x: float, y: float, z: float, arm: Arm = "a") -> dict:
    """Move the gripper tip to (x, y, z), pointing straight down."""
    return await clock.call("move_to", {"x": x, "y": y, "z": z, "arm": arm})


@server.tool()
async def set_gripper(open: bool, arm: Arm = "a") -> dict:
    """Open (true) or close (false) the gripper."""
    return await clock.call("set_gripper", {"open": open, "arm": arm})


@server.tool()
async def go_home(arm: Arm = "a") -> dict:
    """Return the arm to its rest pose."""
    return await clock.call("go_home", {"arm": arm})


@server.tool()
async def place_on(object_name: str, arm: Arm = "a") -> dict:
    """Set the held object down on top of another object (or the top of a stack), carried over it high enough to clear the stack, and release it. Fails with invalid_target when object_name is the object in the gripper."""
    return await clock.call("place_on", {"object_name": object_name, "arm": arm})


@server.tool()
async def weigh(arm: Arm = "a") -> dict:
    """Hold the gripped object still and estimate its mass from the arm's joint torques; answers `grams` (a few grams of sensor noise, reads ~5% low). The load must be at least 0.25 m from this arm's base (too_close_to_weigh otherwise: move_to farther out first)."""
    return await clock.call("weigh", {"arm": arm})


@server.tool()
async def grip_handle(drawer: str, arm: Arm = "a") -> dict:
    """Close the gripper on a drawer's handle post (get_scene lists `drawers`: handle position, how far open, which way it opens) and hold it. While gripping, the arm can only pull, release or set_gripper (holding_handle otherwise)."""
    return await clock.call("grip_handle", {"drawer": drawer, "arm": arm})


@server.tool()
async def pull(dx: float, dy: float, arm: Arm = "a") -> dict:
    """Move the gripped drawer handle (dx, dy) metres in a straight line (world frame, at most 0.10 m), e.g. along the drawer's opens_toward to open it. The drawer stays open only while the handle is held."""
    return await clock.call("pull", {"dx": dx, "dy": dy, "arm": arm})


@server.tool()
async def release(arm: Arm = "a") -> dict:
    """Let go of the gripped drawer handle and lift clear of it; a spring drawer then shuts."""
    return await clock.call("release", {"arm": arm})


@server.tool()
async def rake(object_name: str, arm: Arm = "a") -> dict:
    """Take the rake from its rack, pull an object that is out of reach in toward this arm's base until it can be picked, and put the rake back. Fails with in_reach when the object can already be picked."""
    return await clock.call("rake", {"object_name": object_name, "arm": arm})


@server.tool()
async def park(arm: Arm = "a") -> dict:
    """Raise the arm upright over its base, out of the other arm's way and the camera's view (keeps holding whatever it holds)."""
    return await clock.call("park", {"arm": arm})


@server.tool()
async def wait(seconds: float, arm: Arm = "a") -> dict:
    """Let `seconds` of simulated time pass (0-60) while the other arms keep moving, then return the scene."""
    return await clock.call("wait", {"seconds": seconds, "arm": arm})


@server.tool()
async def end_agent(arm: Arm = "a") -> dict:
    """Harness only: the agent controlling `arm` is finished; it no longer holds the clock."""
    return await clock.call("end_agent", {"arm": arm})


@server.tool()
async def run_parallel(calls: list[dict[str, Any]]) -> dict:
    """Harness only: start several skill calls of one agent ({tool, args}, args with `arm`) at the same step and return when all have finished."""
    return await clock.call("run_parallel", {"calls": calls})


@server.tool()
async def reset_scene(seed: int | None = None, groups: list[list[str]] | None = None) -> dict:
    """Reset the arm and scatter the cubes. With a seed, cube positions are randomized reproducibly (the two-arm task scenes use their own seeded layouts). groups: the arms each agent controls (default: one agent, every arm)."""
    args = {"seed": seed, "groups": groups}
    try:
        clock.configure(groups)
    except ValueError as e:
        out = {"ok": False, "message": str(e), "error": "invalid_args"}
        _record("reset_scene", args, out, start_step=sim.step_count, end_step=sim.step_count, rejected=True)
        return out
    layout = None
    if seed is not None and sim.scene == "kitting":
        layout = _cluttered_layout(random.Random(seed))
    elif seed is not None and sim.scene == "clutter":
        layout = _obstructed_layout(random.Random(seed), sim.setup)
    elif seed is not None and (cell := scene_layout(sim.scene, seed)) is not None:
        layout = cell  # the two-arm task scenes (robomcp.layouts): ranges the scripted policies were probed over
    elif seed is not None:
        rng = random.Random(seed)
        layout, taken = {}, []
        for name in sim.objects:
            while True:
                x, y = rng.uniform(0.15, 0.27), rng.uniform(-0.12, 0.10)
                if all((x - a) ** 2 + (y - b) ** 2 > 0.05**2 for a, b in taken):
                    break
            taken.append((x, y))
            layout[name] = (x, y)
    sim.reset(layout, seed=seed)
    out = _result(True, "scene reset")
    _record("reset_scene", args, out, start_step=0, end_step=sim.step_count)
    return out


def _cluttered_layout(rng: random.Random) -> dict[str, tuple[float, float, float]]:
    """Kitting: every item somewhere in front of the arm, 4.5 cm apart (closer than the 10 cm open jaws, so
    neighbours can get in the way), each turned by a random yaw."""
    layout: dict[str, tuple[float, float, float]] = {}
    for name in sim.objects:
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


def _obstructed_layout(rng: random.Random, setup: dict) -> dict[str, tuple[float, float, float]]:
    """Clutter: `setup.cover` {cover: item} puts the cover over the item; `setup.block` {obstacle: item} stands the
    obstacle just behind the item, where the opening jaw comes down. Everything else is scattered 4.5 cm apart."""
    layout: dict[str, tuple[float, float, float]] = {}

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
    for name in sim.objects:
        if name in layout or name in setup.get("in_tray", []):
            continue
        while not (free(x := rng.uniform(0.15, 0.28), y := rng.uniform(-0.13, 0.10))
                   and all(math.hypot(x - a, y - b) > 0.06 for a, b in staged)):
            pass
        layout[name] = (x, y, square(x, y) if name in SQUARE_TO_ARM else rng.uniform(-math.pi, math.pi))
    return layout


@server.tool()
async def report_infeasible(reason: str, arm: Arm = "a") -> dict:
    """Report that the task (or part of it) cannot be done, and why. Use it instead of giving up silently."""
    return await clock.call("report_infeasible", {"reason": reason, "arm": arm})


@server.tool()
async def start_recording() -> dict:
    """Start recording frames of every subsequent motion."""
    sim.frames.clear()
    sim.record = True
    out = {"ok": True}
    _record("start_recording", {}, out, start_step=sim.step_count, end_step=sim.step_count)
    return out


@server.tool()
async def save_recording(filename: str = "demo.gif") -> dict:
    """Stop recording and save the frames as a GIF under the project's out/ directory."""
    sim.record = False
    args = {"filename": filename}
    if not sim.frames:
        out = {"ok": False, "message": "no frames recorded"}
        _record("save_recording", args, out, start_step=sim.step_count, end_step=sim.step_count)
        return out
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / Path(filename).name
    frames = [PILImage.fromarray(f).resize((480, 360)) for f in sim.frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    out = {"ok": True, "path": str(path), "frames": len(frames)}
    _record("save_recording", args, out, start_step=sim.step_count, end_step=sim.step_count)
    return out


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
