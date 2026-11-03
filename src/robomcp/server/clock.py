"""The lockstep clock: when physics may advance, and how one tool call is carried out.

A scene has one arm ("a") or several ("a", "b", ...). Every motion tool takes `arm` ("a" by default). Agents are
grouped by the arms they control (`reset_scene(groups=...)`; by default one group holds every arm), and every call
belongs to the group of its arm.

Problem it solves. A motion takes seconds of simulated time and milliseconds of wall time; a model takes seconds of
wall time to decide. If physics ran whenever a request arrived, two arms would never move together and every result
would depend on network and model latency. So time is owned by `Clock`:

- A group is *deciding* while it has no call queued or in flight and has not ended (`end_agent`). Right after
  `reset_scene` every group is deciding.
- A request is queued, not run. A *round* happens only when no group is deciding: the queued requests (at most
  one per group) are taken in group order at the current step. Instant tools (get_scene, report_infeasible,
  end_agent) answer at once; motion tools, `wait` and `run_parallel` start jobs on the simulator's lockstep scheduler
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
are deterministic once every group has ended. `run_parallel` starts several motion tools of one group at the same
step; that is how a central agent's parallel tool calls run together without relying on two requests arriving at
once.

Scenes with one arm keep their synchronous path (`_run_alone`): one group, nothing to wait for, so each call runs to
completion with the simulator's synchronous methods, stepping physics exactly as it always has (old episode logs
replay).

Server-level failure codes, besides SkillError's: gate_blocked (safety gate), invalid_args, group_busy,
agent_ended. Rejected calls (`rejected: true` in the log) change nothing and carry no scene.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from robomcp.robot import safety
from robomcp.robot.sim import Job, SkillError, TabletopSim
from robomcp.server.tools import MOTION_TOOLS, TOOLS

if TYPE_CHECKING:
    from robomcp.server.env import Env

INSTANT = {"get_scene", "report_infeasible"}  # answer at the current step; time does not pass
MAX_WAIT_S = 60.0


# --------------------------------------------------------------- one motion tool call, from the catalogue

def primitive_args(tool: str, args: dict) -> tuple[tuple, dict]:
    """Positional and keyword arguments of the motion primitive behind `tool` (robomcp.server.tools)."""
    t = TOOLS[tool]
    return tuple(args[k] for k in t.args), {k: args[k] for k in t.optional if args.get(k) is not None}


def _value(tool: str, result: Any) -> dict:
    """What a finished primitive reports besides ok / message / error: weigh's reading."""
    key = TOOLS[tool].reports
    return {key: result} if key and isinstance(result, (int, float)) else {}


def _gate(sim: TabletopSim, tool: str, args: dict) -> str | None:
    """The safety gate in the frame of the arm that would move."""
    arm = sim.arms[args.get("arm", "a")]
    return safety.check(tool, {k: args[k] for k in TOOLS[tool].args}, base=(float(arm.base[0]), float(arm.base[1])),
                        yaw=arm.yaw, arm=arm.key)


def _status(tool: str, result: Any) -> dict:
    """ok / message / error (+ weigh's grams) of a primitive that returned `result`."""
    ok = result is not False
    value = _value(tool, result)
    message = f"weighed {value['grams']} g" if value else "done" if ok else "skill finished but the check failed"
    return {"ok": ok, "message": message, "error": None, **value}


def _job_status(tool: str, job: Job) -> dict:
    """ok / message / error of a finished job (no scene: observing reads perception, which may draw noise)."""
    if job.error is not None:
        return {"ok": False, "message": str(job.error), "error": job.error.code}
    return _status(tool, job.result)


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
    subs: list[dict] = field(default_factory=list)  # motion tools: one entry each (run_parallel: several)


class Clock:
    """Groups of arms, their calls, and when physics may advance (see the module docstring)."""

    def __init__(self, env: Env) -> None:
        self.env = env
        self.configure(None)

    def configure(self, groups: list[list[str]] | None) -> None:
        """Groups for the episode: each arm in exactly one group (ValueError otherwise, changing nothing). Calls
        still queued or running get a `reset` failure and are not logged."""
        sim = self.env.sim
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
        sim = self.env.sim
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
                if sub.get("tool") not in MOTION_TOOLS:  # (the logged message keeps its old wording)
                    return ("invalid_args",
                            f"run_parallel runs skills ({', '.join(MOTION_TOOLS)}), not {sub.get('tool')!r}")
                missing = [k for k in TOOLS[sub["tool"]].args if k not in sub_args]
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
        sim = self.env.sim
        if set(self.group_of) != set(sim.arms):  # the simulator was swapped (tests, replay) without a reset
            self.configure(None)
        arm = (args["calls"][0].get("args", {}).get("arm", "a") if tool == "run_parallel" and args.get("calls")
               and isinstance(args["calls"][0], dict) else args.get("arm", "a"))
        if (why := self._reject(tool, args)) is not None:
            out = {"ok": False, "message": why[1], "error": why[0]}
            self.env.record(tool, args, out, arm=arm, group=self.group_of.get(arm), start_step=sim.step_count,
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
        sim = self.env.sim
        sim.settle_pending()
        for g in sorted(self.queued):
            call = self.queued.pop(g)
            call.start_step = sim.step_count
            self._begin(call)

    def _begin(self, call: Call) -> None:
        sim = self.env.sim
        if call.tool == "get_scene":
            return self._finish(call, sim.observe())
        if call.tool == "report_infeasible":
            sim.reported_infeasible = call.args["reason"]
            return self._finish(call, self.env.result(True, "reported"))
        if call.tool == "end_agent":
            self.ended[call.group] = True
            return self._finish(call, {"ok": True, "message": "ended", "error": None})
        if call.tool == "wait":
            steps = round(call.args["seconds"] / sim.model.opt.timestep)
            call.jobs = [sim.start_world("wait", TabletopSim.settle_steps(steps))]
        else:
            subs = call.args["calls"] if call.tool == "run_parallel" else [{"tool": call.tool, "args": call.args}]
            for sub in subs:
                tool, args = sub["tool"], sub.get("args", {})
                entry: dict = {"tool": tool, "args": args, "arm": args.get("arm", "a"), "start_step": call.start_step,
                               "end_step": call.start_step, "job": None}
                reason = _gate(sim, tool, args) if tool in safety.GATED_TOOLS else None
                if reason:
                    entry.update(ok=False, message=f"blocked by safety gate: {reason}", error="gate_blocked",
                                 blocked=True)
                else:
                    try:
                        pos, kw = primitive_args(tool, args)
                        entry["job"] = sim.start(entry["arm"], TOOLS[tool].primitive or "", *pos, **kw)
                        call.jobs.append(entry["job"])
                    except SkillError as e:  # arm_busy: two calls in one run_parallel for the same arm
                        entry.update(ok=False, message=str(e), error=e.code)
                call.subs.append(entry)
        if call.jobs:
            self.busy[call.group] = call
        else:
            self._finish(call, self._outcome(call))

    def _tick(self) -> None:
        self.env.sim.advance(until="any")
        for g, call in enumerate(self.busy):
            if call is not None and all(j.done for j in call.jobs):
                self.busy[g] = None
                self._finish(call, self._outcome(call))

    def _combine(self, subs: list[dict]) -> dict:
        """run_parallel's answer: each sub-call's outcome and the scene once, after the last one finished."""
        results = [{k: s[k] for k in ("tool", "arm", "ok", "message", "error", "grams", "start_step", "end_step")
                    if k in s} for s in subs]
        failed = next((r for r in results if not r["ok"]), None)
        return {"ok": failed is None, "message": "; ".join(f"{r['arm']} {r['tool']}: {r['message']}" for r in results),
                "error": failed["error"] if failed else None, "results": results, "scene": self.env.sim.observe()}

    def _outcome(self, call: Call) -> dict:
        if call.tool == "wait":
            return self.env.result(True, f"waited {call.args['seconds']} s")
        for s in call.subs:
            if s["job"] is not None:
                job = s["job"]
                s["end_step"] = job.end_step
                s.update(_job_status(s["tool"], job))
        if call.tool == "run_parallel":
            return self._combine(call.subs)
        s = call.subs[0]
        out = {**self.env.result(s["ok"], s["message"], s["error"]), **({"grams": s["grams"]} if "grams" in s else {})}
        return {**out, "blocked": True} if s.get("blocked") else out

    def _finish(self, call: Call, out: dict) -> None:
        calls = ([{k: s[k] for k in ("tool", "args", "arm", "start_step", "end_step")} for s in call.subs]
                 if call.tool == "run_parallel" else None)
        self.env.record(call.tool, call.args, out, arm=call.arm, group=call.group, start_step=call.start_step,
                        end_step=self.env.sim.step_count, calls=calls)
        if call.future is not None and not call.future.done():
            call.future.set_result(out)

    # ------------------------------------------------------------- one arm

    def _run_alone(self, call: Call) -> dict:
        """One arm, one group: run the call to completion with the synchronous primitives, exactly as before the
        clock existed (same physics steps, same pose-frame cadence)."""
        sim = self.env.sim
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
            out = self.env.result(True, "reported")
        elif t == "end_agent":
            self.ended[0] = True
            out = {"ok": True, "message": "ended", "error": None}
        elif t == "wait":
            sim.settle_pending()
            sim._settle(round(args["seconds"] / sim.model.opt.timestep))
            out = self.env.result(True, f"waited {args['seconds']} s")
        elif t == "run_parallel":  # one arm does one thing at a time
            for sub in args["calls"]:
                start = sim.step_count
                r = self._primitive_alone(sub["tool"], sub.get("args", {}))
                call.subs.append({"tool": sub["tool"], "args": sub.get("args", {}), "arm": call.arm,
                                  "start_step": start, "end_step": sim.step_count, **r})
            out = self._combine(call.subs)
        else:
            out = self._primitive_alone(t, args)
        self._finish(call, out)
        return out

    def _primitive_alone(self, tool: str, args: dict) -> dict:
        sim = self.env.sim
        reason = _gate(sim, tool, args) if tool in safety.GATED_TOOLS else None
        if reason:
            sim.settle_pending()
            return {**self.env.result(False, f"blocked by safety gate: {reason}", "gate_blocked"), "blocked": True}
        sim.settle_pending()
        pos, kw = primitive_args(tool, args)
        try:
            out = sim.run(TOOLS[tool].primitive or "", *pos, arm=args.get("arm", "a"), **kw)
        except SkillError as e:
            return self.env.result(False, str(e), e.code)
        st = _status(tool, out)
        return {**self.env.result(st["ok"], st["message"]), **_value(tool, out)}
