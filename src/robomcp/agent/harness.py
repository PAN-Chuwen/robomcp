"""A small agent harness that drives the RoboMCP tools with an LLM.

Three modes, so the same model can be compared under different harness designs:
  bare    plain agent loop: model calls tools until it stops
  verify  + a verifier sub-agent (fresh context) that checks the final scene; failures go back to the executor
  plan    + a planner sub-agent that checks feasibility and writes the steps first, then executor + verifier
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from robomcp.agent.llm import LLM, PROJECT_ROOT, Usage, mcp_to_openai_tools
from robomcp.server.tools import ARM_TOOLS, MULTI_ARM_TOOLS
from robomcp.agent.loop import Run, tool_loop
from robomcp.agent.observation import parse_json, parse_json_strict
from robomcp.agent.plugins import Plugin
from robomcp.agent.plugins.recovery import Recovery
from robomcp.agent.plugins.reobserve import Reobserve
from robomcp.agent.prompts import EXECUTOR_PROMPT, MEMORY_HEADER, PLANNER_PROMPT, VERIFIER_PROMPT

TRACE_DIR = PROJECT_ROOT / "out" / "traces"
# v3: the trace holds the agent side (plan, tool calls, verdicts); each robot call carries the index of its step
# in the environment's own episode log (<run>.env.jsonl: observation + ground truth per call), which is what
# scoring and replay (robomcp.eval.replay) read.
TRACE_VERSION = 3
# Harness-only or not text-model friendly. end_agent and run_parallel are the harness's side of the lockstep clock
# (robomcp.server): the harness ends its agent's group and batches parallel tool calls itself.
HIDDEN_TOOLS = {"look", "start_recording", "save_recording", "reset_scene", "end_agent", "run_parallel"}
# Which tools exist for two-arm scenes, move an arm, or take `arm` comes from the server's catalogue (robomcp.server.tools).
# The two-arm tools (park, wait, place_on .. rake) are offered to the model only with several arms, so the single-arm
# tool list stays as it was (evals stay comparable).

# Harness design space (docs/roadmap.md, D3). A configuration picks one option per axis; bare / verify / plan are
# presets. planning: plan before executing. verification: an LLM verifier compares the scenes before and after.
# reobserve: before the executor's "done" is accepted, the harness reads the scene again and hands it back (a
# closed loop without a verifier call). recovery: "guided" appends what a failure code usually calls for.
# `harness` picks the architecture: "classic" is the single executor shaped by the axes above;
# closed_loop / hierarchical / orchestrator / code / dsh / world_model are the designs in robomcp.agent.architectures;
# central / central_critique / dialog / dag coordinate two arms (robomcp.agent.coordination).
# policy (world_model only): "code" picks each step by fixed rules over the world model, "llm" asks the model.
# executor_model (free, not an axis): a second model for the executor loop; the planner, verifier and reflector
# stay on the main model (Plan-and-Act: a strong planner over a cheap executor).
# memory (free, not an axis): {"lessons": [str, ...]} learned on earlier episodes (robomcp.agent.memory). Part of the
# agent version's config, so its content hash pins the snapshot: lessons are read-only while an experiment runs.
AXES: dict[str, tuple] = {"harness": ("classic", "closed_loop", "hierarchical", "orchestrator", "code", "dsh",
                                      "world_model", "central", "central_critique", "dialog", "dag"),
                          "policy": ("code", "llm"),
                          "planning": ("none", "upfront"), "verification": ("none", "end"),
                          "reobserve": (False, True), "recovery": ("free", "guided")}
_CLASSIC = {"harness": "classic", "planning": "none", "verification": "none", "reobserve": False,
            "recovery": "free"}
PRESETS = {
    "bare": _CLASSIC,
    "verify": {**_CLASSIC, "verification": "end"},
    "plan": {**_CLASSIC, "planning": "upfront", "verification": "end"},
    "closed_loop": {**_CLASSIC, "harness": "closed_loop", "recovery": "guided"},  # looks again itself (on_done)
    "hierarchical": {**_CLASSIC, "harness": "hierarchical", "recovery": "guided"},
    "orchestrator": {**_CLASSIC, "harness": "orchestrator", "recovery": "guided"},
    "code": {**_CLASSIC, "harness": "code"},  # failure codes reach the program as return values, not hints
    "dsh": {**_CLASSIC, "harness": "dsh"},  # DeepSeek Harness's loop shape; it gives no recovery hints either
    "world_model": {**_CLASSIC, "harness": "world_model", "policy": "code"},
    "world_model_llm": {**_CLASSIC, "harness": "world_model", "policy": "llm"},
    # Two arms (robomcp.agent.coordination): one central LLM, central + a critic per arm, one LLM per arm talking on a
    # board, or a dependency graph dispatched by code.
    "central": {**_CLASSIC, "harness": "central"},
    "central_critique": {**_CLASSIC, "harness": "central_critique"},
    "dialog": {**_CLASSIC, "harness": "dialog"},
    "dag": {**_CLASSIC, "harness": "dag"},
}


MAX_LESSONS, MAX_LESSON_CHARS = 12, 300


def _memory(value) -> dict:
    """Validate the `memory` option: exactly {"lessons": [...]}, at most MAX_LESSONS non-empty strings."""
    if not isinstance(value, dict) or set(value) != {"lessons"} or not isinstance(value["lessons"], list):
        raise ValueError('memory must be {"lessons": [str, ...]}')
    lessons = value["lessons"]
    if len(lessons) > MAX_LESSONS:
        raise ValueError(f"memory holds at most {MAX_LESSONS} lessons")
    for lesson in lessons:
        if not isinstance(lesson, str) or not lesson.strip() or len(lesson) > MAX_LESSON_CHARS:
            raise ValueError(f"each lesson must be a non-empty string of at most {MAX_LESSON_CHARS} characters")
    return {"lessons": list(lessons)}


def memory_note(config: dict) -> str:
    """The lessons section appended to model-facing prompts; empty without lessons, so prompts stay unchanged."""
    lessons = (config.get("memory") or {}).get("lessons") or []
    if not lessons:
        return ""
    return "\n\n" + MEMORY_HEADER + "\n" + "\n".join(f"- {lesson}" for lesson in lessons)


def harness_config(config: dict | None = None) -> dict:
    """A full axis configuration: the preset named by `mode` (default plan), overridden per axis."""
    config = dict(config or {})
    mode = config.pop("mode", "plan")
    if mode not in PRESETS:
        raise ValueError(f"mode must be one of {sorted(PRESETS)}")
    out = dict(PRESETS[mode])
    for axis, value in config.items():
        if axis in AXES:
            if value not in AXES[axis]:
                raise ValueError(f"{axis} must be one of {AXES[axis]}")
            out[axis] = value
    if config.get("executor_model"):
        if not isinstance(config["executor_model"], str):
            raise ValueError("executor_model must be a model name")
        out["executor_model"] = config["executor_model"]
    if config.get("memory") is not None:
        out["memory"] = _memory(config["memory"])
    return out


LIVE_DIR = PROJECT_ROOT / "out" / "live"


def _server_params(episode_log: Path, live: bool, slip: float = 0.0,
                   slip_mode: str = "immediate", perception: dict | None = None,
                   scene: str = "tabletop", scenario: dict | None = None) -> StdioServerParameters:
    env = dict(os.environ)
    env["ROBOMCP_SCENE"] = scene
    scenario = scenario or {}
    env["ROBOMCP_SETUP"] = json.dumps(scenario.get("setup", {}))
    env["ROBOMCP_COWORKER_AFTER"] = str(scenario.get("coworker_after", 0))
    perception = perception or {}
    env["ROBOMCP_PERCEPTION"] = perception.get("mode", "oracle")
    env["ROBOMCP_DEPTH_NOISE_M"] = str(perception.get("depth_noise_m", 0.0))
    env["ROBOMCP_EXTRINSIC"] = ",".join(str(v) for v in perception.get("extrinsic", (0, 0, 0, 0)))
    env["ROBOMCP_EPISODE_LOG"] = str(episode_log)
    if live:
        env["ROBOMCP_LIVE_DIR"] = str(LIVE_DIR)
    env["ROBOMCP_SLIP"] = str(slip)
    env["ROBOMCP_SLIP_MODE"] = slip_mode
    return StdioServerParameters(command=sys.executable, args=["-m", "robomcp.server"], env=env)


def model_tools(mcp_tools, multi_arm: bool) -> list[dict]:
    """The robot tools the model sees. With one arm: no park / wait and no `arm` parameter, so the tool list is
    exactly what it was before arms existed (single-arm evals stay comparable)."""
    tools = mcp_to_openai_tools(mcp_tools, HIDDEN_TOOLS | (set() if multi_arm else MULTI_ARM_TOOLS))
    if not multi_arm:
        for t in tools:
            params = t["function"]["parameters"]
            for name in ("arm", "tray"):
                params.get("properties", {}).pop(name, None)
                if name in params.get("required", []):
                    params["required"].remove(name)
    return tools


def _text(result) -> str:
    parts = [c.text for c in result.content if hasattr(c, "text")]
    return "\n".join(parts) if parts else str(result)



class _Hooks(Plugin):
    """An architecture's ad-hoc hooks passed to Harness._executor, as a plugin."""

    def __init__(self, on_result, on_done, handlers, on_step) -> None:
        self.on_result, self.on_done, self.handlers, self.on_step = on_result, on_done, handlers, on_step

    def handled(self) -> set[str]:
        return set(self.handlers)

    async def handle(self, run: Run, name: str, args: dict) -> str:
        return await self.handlers[name](args)

    def before_model(self, run: Run, messages: list[dict]) -> None:
        if self.on_step:
            self.on_step(messages)

    def after_tool(self, run: Run, name: str, args: dict, out: str) -> str:
        return out + self.on_result(name, args, out) if self.on_result else out

    async def before_done(self, run: Run) -> str | None:
        return await self.on_done() if self.on_done else None


@dataclass
class RunResult:
    goal: str
    mode: str
    final_text: str = ""
    tool_calls: int = 0
    verifier_rounds: int = 0
    planner: dict | None = None
    seconds: float = 0.0
    trace_path: str = ""
    episode_log: str = ""
    robot_steps: int = 0  # robot calls so far; the next call is this step of the episode log
    scene_before: dict = field(default_factory=dict)  # what the agent saw
    scene_after: dict = field(default_factory=dict)
    truth_before: dict = field(default_factory=dict)  # ground truth from the episode log, for scoring
    truth_after: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    failures: list = field(default_factory=list)  # (step, tool, failure code) of every failed robot call
    reported: str | None = None  # the last report_infeasible reason, as the harness saw it go out
    think_calls: int = 0  # orchestrator: consult_planner / verify / inspect_image calls
    sim_seconds: float = 0.0  # the simulated clock when the episode ended (makespan; thinking costs no sim time)


class Harness:
    def __init__(self, mode: str = "plan", max_turns: int = 20, max_verify: int = 2, verbose: bool = True,
                 on_event=None, live: bool = False, slip: float = 0.0, slip_mode: str = "immediate",
                 llm: LLM | None = None, trace_dir: Path = TRACE_DIR, perception: dict | None = None,
                 scene: str = "tabletop", config: dict | None = None, scenario: dict | None = None):
        self.config = harness_config({"mode": mode, **(config or {})})
        # Lessons are content, not design: verify with lessons is still verify.
        design = {k: v for k, v in self.config.items() if k != "memory"}
        self.mode = mode if design == PRESETS.get(mode) else "custom"
        self.max_turns, self.max_verify, self.verbose = max_turns, max_verify, verbose
        self.on_event, self.live = on_event, live  # on_event(dict) feeds the web console
        self.slip = slip  # probability of a silent placement failure injected by the simulator
        self.slip_mode = slip_mode  # "immediate" (visible in the tool result) or "delayed" (tool result is stale)
        self.perception = perception  # perception mode and sensor error for the server (robomcp.robot.perception)
        self.scene = scene  # robomcp.robot.sim.SCENES
        self.scenario = scenario or {}  # the task's environment scenario (robomcp.eval.tasks.Task.scenario)
        self.llm = llm or LLM()  # injectable: the platform worker and tests pass their own client
        # The executor loop's model: the main one, or `executor_model` sharing its usage counter (tokens add up).
        self.llm_exec = self.llm
        if self.config.get("executor_model"):
            self.llm_exec = LLM(model=self.config["executor_model"])
            self.llm_exec.usage = self.llm.usage
        self.trace_dir = trace_dir
        self.arms: list[str] | None = None  # set per run: the scene's arms when it has several, else None

    # ------------------------------------------------------------------ utils

    def _log(self, res: RunResult, kind: str, **data) -> None:
        event = {"t": round(time.time(), 3), "kind": kind, **data}
        res.events.append(event)
        if self.on_event:
            self.on_event(event)
        if self.verbose:
            line = {
                "plan": lambda: f"[规划] feasible={data['plan'].get('feasible')} 步骤={data['plan'].get('steps')} 理由={data['plan'].get('reason')}",
                "tool": lambda: f"[执行] {data['name']}({json.dumps(data['args'], ensure_ascii=False)}) -> {data['summary']}",
                "say": lambda: f"[执行] 说：{data['text']}",
                "verify": lambda: f"[校验] passed={data['verdict'].get('passed')} 理由={data['verdict'].get('reason')}",
            }.get(kind, lambda: f"[{kind}] {data}")()
            print(line, flush=True)

    @staticmethod
    def _summary(text: str) -> str:
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            return text[:80]
        if "ok" in d:
            return f"ok={d['ok']} {d.get('message', '')}"
        return "scene read"

    def _with_memory(self, prompt: str) -> str:
        """A model-facing prompt with the learned lessons appended (unchanged without lessons). Not for verifiers:
        they judge from facts."""
        return prompt + memory_note(self.config)

    # --------------------------------------------------------------- sub-agents

    def _plan(self, goal: str, scene: str) -> dict:
        msg = self.llm.chat([
            {"role": "system", "content": self._with_memory(PLANNER_PROMPT)},
            {"role": "user", "content": f"任务：{goal}\n当前场景：{scene}"},
        ])
        return parse_json(msg.content or "") or {"feasible": True, "reason": "planner output unparsable", "steps": []}

    def _verify(self, goal: str, before: str, after: str, claim: str, res: RunResult | None = None) -> dict:
        # Facts beside the scenes: a part of an order explained in prose but never reported is not done.
        facts = ""
        if res is not None:
            facts = (f"\n已上报的不可行原因（report_infeasible）：{res.reported or '无'}"
                     f"\n失败记录：{'；'.join(f'第{s}步 {t}: {c}' for s, t, c in res.failures) or '无'}")
        msg = self.llm.chat([
            {"role": "system", "content": VERIFIER_PROMPT},
            {"role": "user", "content": f"任务：{goal}\n执行者的说法：{claim}\n执行前的场景：{before}\n执行后的场景：{after}{facts}"},
        ])
        return parse_json(msg.content or "") or {"passed": False, "reason": "verifier output unparsable"}

    # ----------------------------------------------------------------- the loop

    async def _call(self, robot: Client, res: RunResult, name: str, args: dict, by: str = "harness",
                    raw: bool = False, arm: str | None = None):
        """Call a robot tool and log it with its episode step; `by` is "executor" or "harness".

        Every robot call must go through here: the step numbers tie the trace to the episode log.
        With several arms, a tool that takes `arm` gets `arm` (default: this agent's first arm) unless the args
        name one. Returns the text of the result, or the MCP result itself with raw=True (images).
        """
        if self.arms and name in ARM_TOOLS and "arm" not in args:
            args = {**args, "arm": arm or self.arms[0]}
        result = await robot.call_tool(name, args)
        out = _text(result)
        step, res.robot_steps = res.robot_steps, res.robot_steps + 1
        try:
            parsed = parse_json_strict(out)
        except json.JSONDecodeError:
            parsed = {}
        if name == "run_parallel" and "results" in parsed:
            res.failures += [(step, r["tool"], r["error"]) for r in parsed["results"] if not r["ok"]]
        elif parsed.get("ok") is False:
            res.failures.append((step, name, parsed.get("error")))
        if name == "report_infeasible":
            res.reported = str(args.get("reason", ""))
        if by == "executor":
            self._log(res, "tool", name=name, args=args, summary=self._summary(out), step=step)
        else:
            res.events.append({"t": round(time.time(), 3), "kind": "harness_call", "name": name, "args": args,
                               "step": step})
        return result if raw else out

    def loop_plugins(self) -> list[Plugin]:
        """The plugins every executor loop of this harness gets from the config axes (fresh per loop)."""
        return [*([Recovery()] if self.config["recovery"] == "guided" else []),
                *([Reobserve()] if self.config["reobserve"] else [])]

    async def _executor(self, robot: Client, tools: list[dict], messages: list[dict], res: RunResult,
                        max_turns: int | None = None, on_result=None, on_done=None, handlers=None,
                        on_step=None) -> str:
        """The tool loop (robomcp.agent.loop) with the config's plugins, plus an architecture's own hooks:
        on_result(name, args, out) -> text appended to a tool result; on_done() -> a message that sends the executor
        back to work, or None; handlers: {tool name: async (args) -> str} for tools the harness answers itself;
        on_step(messages) before every model request (compaction). Order: recovery, these hooks, reobserve."""
        plugins = self.loop_plugins()
        hooks = _Hooks(on_result, on_done, handlers or {}, on_step)
        at = 1 if plugins and isinstance(plugins[0], Recovery) else 0
        plugins.insert(at, hooks)
        return await tool_loop(Run(self, robot, res), messages, tools, plugins, max_turns)

    async def _parallel(self, robot: Client, res: RunResult, calls: list[tuple[str, dict]]) -> list[str]:
        """Skill calls the model issued together, started at the same sim step (run_parallel); one result text per
        call, each with the scene after the last one finished."""
        assert self.arms
        subs = [{"tool": name, "args": {**args, "arm": args.get("arm", self.arms[0])}} for name, args in calls]
        out = await self._call(robot, res, "run_parallel", {"calls": subs}, by="executor")
        parsed = parse_json_strict(out)
        if "results" not in parsed:  # refused as a whole (unknown arm, arms of another agent)
            return [out] * len(calls)
        return [json.dumps({"ok": r["ok"], "message": r["message"], "error": r["error"], "scene": parsed["scene"]},
                           indent=2, ensure_ascii=False) for r in parsed["results"]]

    async def run(self, goal: str, seed: int | None = None, record: str | None = None) -> RunResult:
        res = RunResult(goal=goal, mode=self.mode)
        self.llm.usage = Usage()
        t0 = time.time()
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{self.mode}-{uuid.uuid4().hex[:6]}"  # unique across parallel evals
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        res.trace_path = str(self.trace_dir / f"{run_id}.jsonl")
        res.episode_log = str(self.trace_dir / f"{run_id}.env.jsonl")
        self._log(res, "start", goal=goal, mode=self.mode, config=self.config, seed=seed, slip=self.slip,
                  slip_mode=self.slip_mode, perception=self.perception, scene=self.scene, trace_version=TRACE_VERSION, episode_log=Path(res.episode_log).name,
                  mujoco=mujoco.__version__, model=self.llm.model)
        self.arms = None
        if "memory" in self.config:
            self._log(res, "memory", lessons=len(self.config["memory"]["lessons"]))
        async with Client(_server_params(Path(res.episode_log), self.live, self.slip, self.slip_mode,
                                         self.perception, self.scene, self.scenario)) as robot:
            reset = parse_json_strict(await self._call(robot, res, "reset_scene", {"seed": seed} if seed is not None else {}))
            grippers = reset.get("scene", {}).get("grippers")
            self.arms = list(grippers) if grippers else None  # one central agent: every arm, one group
            tools = model_tools((await robot.list_tools()).tools, multi_arm=self.arms is not None)
            if record:
                await self._call(robot, res, "start_recording", {})
            scene = await self._call(robot, res, "get_scene", {})
            res.scene_before, before = json.loads(scene), res.robot_steps - 1

            await self._solve(robot, tools, goal, scene, res)
            if self.arms:  # the agent is done: its group no longer holds the lockstep clock
                await self._call(robot, res, "end_agent", {})

            res.scene_after, after = json.loads(await self._call(robot, res, "get_scene", {})), res.robot_steps - 1
            if record:
                saved = await self._call(robot, res, "save_recording", {"filename": record})
                self._log(res, "recording", info=saved)
        log = [json.loads(line) for line in Path(res.episode_log).read_text().splitlines()]
        steps = [r for r in log if r["kind"] == "step"]
        res.truth_before, res.truth_after = steps[before]["truth"], steps[after]["truth"]
        ends = [r["end_step"] for r in steps if "end_step" in r]
        res.sim_seconds = round(max(ends) * log[0].get("timestep", 0.005), 3) if ends else 0.0
        self._log(res, "scored_steps", before=before, after=after)
        return self._finish(res, t0)

    async def _solve(self, robot: Client, tools: list[dict], goal: str, scene: str, res: RunResult) -> None:
        if self.config["harness"] != "classic":
            from robomcp.agent import architectures, coordination

            solvers = {**architectures.SOLVERS, **coordination.SOLVERS}
            await solvers[self.config["harness"]](self, robot, tools, goal, scene, res)
            return
        user = f"任务：{goal}"
        if self.config["planning"] == "upfront":
            plan = self._plan(goal, scene)
            res.planner = plan
            self._log(res, "plan", plan=plan)
            if not plan.get("feasible", True):
                res.final_text = f"planner: infeasible — {plan.get('reason')}"
                # The planner's refusal is the harness's report: infeasible orders only count when reported.
                await self._call(robot, res, "report_infeasible", {"reason": str(plan.get("reason"))})
                return
            user += "\n计划步骤：" + "；".join(plan.get("steps", []))

        messages = [{"role": "system", "content": self._with_memory(EXECUTOR_PROMPT)},
                    {"role": "user", "content": user}]
        res.final_text = await self._executor(robot, tools, messages, res)

        if self.config["verification"] == "end":
            for _ in range(self.max_verify):
                after = await self._call(robot, res, "get_scene", {})
                verdict = self._verify(goal, scene, after, res.final_text, res)
                res.verifier_rounds += 1
                self._log(res, "verify", verdict=verdict)
                if verdict.get("passed"):
                    break
                messages.append({"role": "user", "content": f"校验未通过：{verdict.get('reason')}。请根据最新场景继续完成任务。"})
                res.final_text = await self._executor(robot, tools, messages, res)

    def _finish(self, res: RunResult, t0: float) -> RunResult:
        res.seconds = round(time.time() - t0, 1)
        u = self.llm.usage
        self._log(res, "done", final=res.final_text, tool_calls=res.tool_calls, seconds=res.seconds,
                  sim_seconds=res.sim_seconds,
                  model_calls=u.calls, prompt_tokens=u.prompt, cache_hit_rate=round(u.hit_rate, 3))
        with Path(res.trace_path).open("w") as f:
            for e in res.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        return res

