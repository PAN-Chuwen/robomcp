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

TRACE_DIR = PROJECT_ROOT / "out" / "traces"
# v3: the trace holds the agent side (plan, tool calls, verdicts); each robot call carries the index of its step
# in the environment's own episode log (<run>.env.jsonl: observation + ground truth per call), which is what
# scoring and replay (robomcp.agent.replay) read.
TRACE_VERSION = 3
HIDDEN_TOOLS = {"look", "start_recording", "save_recording", "reset_scene"}  # harness-only or not text-model friendly

EXECUTOR_PROMPT = """你控制一台桌面机械臂（MuJoCo 仿真）。坐标单位是米：+x 向前，+y 向左，z 向上，桌面 z=0。
规则：
1. 先调用 get_scene 看清场景，只操作场景里真实存在的物体。
2. 优先用 pick + place_in_tray / place_at 这些技能，move_to 只在必要时用；托盘、箱子都用 place_in_tray。
3. 每个技能都会返回 ok、message、error（失败码）和最新场景；ok=false 时根据 error 和 message 调整，不要假装成功。
4. 任务或其中一部分做不到（比如物体不存在、够不到、反复抓不起来），调用 report_infeasible 说明原因，然后停止。
5. 完成后用一两句话说明结果，不要再调用工具。"""

PLANNER_PROMPT = """你是机械臂任务的规划者。根据任务和当前场景，判断任务能否完成，并写出步骤。
只输出 JSON：{"feasible": true/false, "reason": "一句话", "steps": ["步骤1", "步骤2", ...]}
步骤用可执行的技能描述，比如 "pick red_cube"、"place_in_tray"。物体不存在时 feasible=false。"""

VERIFIER_PROMPT = """你是校验者。对比执行前和执行后的场景，判断任务是否真正完成。
任务里提到的"最远"、"不要动"等都以执行前的场景为准。
如果任务要求的物体在执行前的场景里根本不存在，执行者拒绝执行且没有移动任何物体，就算通过。
只看场景数据，不要相信执行者自己的说法。只输出 JSON：{"passed": true/false, "reason": "一句话"}"""


# Harness design space (docs/roadmap.md, D3). A configuration picks one option per axis; bare / verify / plan are
# presets. planning: plan before executing. verification: an LLM verifier compares the scenes before and after.
# reobserve: before the executor's "done" is accepted, the harness reads the scene again and hands it back (a
# closed loop without a verifier call). recovery: "guided" appends what a failure code usually calls for.
AXES: dict[str, tuple] = {"planning": ("none", "upfront"), "verification": ("none", "end"),
                          "reobserve": (False, True), "recovery": ("free", "guided")}
PRESETS = {
    "bare": {"planning": "none", "verification": "none", "reobserve": False, "recovery": "free"},
    "verify": {"planning": "none", "verification": "end", "reobserve": False, "recovery": "free"},
    "plan": {"planning": "upfront", "verification": "end", "reobserve": False, "recovery": "free"},
}
MAX_REOBSERVE = 2
RECOVERY_HINTS = {
    "grasp_missed": "夹爪合上时没夹到东西。先 get_scene 确认物体现在的位置再重试；同一个物体连续两次失败就 report_infeasible。",
    "blocked": "机械臂被挡住了（碰到别的物体或箱壁）。先 get_scene 看看是什么挡住了；可以先处理别的物品，仍然不行就 report_infeasible。",
    "unreachable": "目标超出机械臂的可达范围，重试没有用：report_infeasible 并说明是哪个物体。",
    "not_detected": "相机没看到这个物体：先 get_scene（会把机械臂移出视野）再确认；仍然没有就 report_infeasible。",
    "unknown_object": "场景里没有这个物体，不要猜别的名字：report_infeasible 并说明。",
    "already_in_tray": "这个物体已经在箱子里了，跳过它。",
    "tray_full": "箱子满了：report_infeasible。",
    "gate_blocked": "安全闸拦下了这个坐标：换一个在工作空间内的目标。",
}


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


def _text(result) -> str:
    parts = [c.text for c in result.content if hasattr(c, "text")]
    return "\n".join(parts) if parts else str(result)


def _json(text: str) -> dict:
    """Parse the first JSON object in a model reply (models sometimes wrap it in ``` fences)."""
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1]) if start >= 0 < end else {}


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


class Harness:
    def __init__(self, mode: str = "plan", max_turns: int = 20, max_verify: int = 2, verbose: bool = True,
                 on_event=None, live: bool = False, slip: float = 0.0, slip_mode: str = "immediate",
                 llm: LLM | None = None, trace_dir: Path = TRACE_DIR, perception: dict | None = None,
                 scene: str = "tabletop", config: dict | None = None, scenario: dict | None = None):
        self.config = harness_config({"mode": mode, **(config or {})})
        self.mode = mode if self.config == PRESETS.get(mode) else "custom"
        self.max_turns, self.max_verify, self.verbose = max_turns, max_verify, verbose
        self.on_event, self.live = on_event, live  # on_event(dict) feeds the web console
        self.slip = slip  # probability of a silent placement failure injected by the simulator
        self.slip_mode = slip_mode  # "immediate" (visible in the tool result) or "delayed" (tool result is stale)
        self.perception = perception  # perception mode and sensor error for the server (robomcp.perception)
        self.scene = scene  # robomcp.sim.SCENES
        self.scenario = scenario or {}  # the task's environment scenario (robomcp.agent.tasks.Task.scenario)
        self.llm = llm or LLM()  # injectable: the platform worker and tests pass their own client
        self.trace_dir = trace_dir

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
        return "场景已读取"

    # --------------------------------------------------------------- sub-agents

    def _plan(self, goal: str, scene: str) -> dict:
        msg = self.llm.chat([
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": f"任务：{goal}\n当前场景：{scene}"},
        ])
        return _json(msg.content or "") or {"feasible": True, "reason": "planner output unparsable", "steps": []}

    def _verify(self, goal: str, before: str, after: str, claim: str) -> dict:
        msg = self.llm.chat([
            {"role": "system", "content": VERIFIER_PROMPT},
            {"role": "user", "content": f"任务：{goal}\n执行者的说法：{claim}\n执行前的场景：{before}\n执行后的场景：{after}"},
        ])
        return _json(msg.content or "") or {"passed": False, "reason": "verifier output unparsable"}

    # ----------------------------------------------------------------- the loop

    async def _call(self, robot: Client, res: RunResult, name: str, args: dict, by: str = "harness") -> str:
        """Call a robot tool and log it with its episode step; `by` is "executor" or "harness".

        Every robot call must go through here: the step numbers tie the trace to the episode log.
        """
        out = _text(await robot.call_tool(name, args))
        step, res.robot_steps = res.robot_steps, res.robot_steps + 1
        if by == "executor":
            self._log(res, "tool", name=name, args=args, summary=self._summary(out), step=step)
        else:
            res.events.append({"t": round(time.time(), 3), "kind": "harness_call", "name": name, "args": args,
                               "step": step})
        return out

    async def _executor(self, robot: Client, tools: list[dict], messages: list[dict], res: RunResult) -> str:
        reobserved, acted = 0, False
        for _ in range(self.max_turns):
            msg = self.llm.chat(messages, tools)
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                self._log(res, "say", text=msg.content)
                if self.config["reobserve"] and acted and reobserved < MAX_REOBSERVE:
                    # Look again before accepting "done": the last tool result may already be stale.
                    scene = await self._call(robot, res, "get_scene", {})
                    reobserved, acted = reobserved + 1, False
                    self._log(res, "reobserve", round=reobserved)
                    messages.append({"role": "user", "content": f"完成前复查，最新场景：{scene}\n"
                                     "如果任务确实已经完成，简短确认；否则继续操作。"})
                    continue
                return msg.content or ""
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                out = await self._call(robot, res, call.function.name, args, by="executor")
                res.tool_calls += 1
                acted = acted or call.function.name not in ("get_scene", "report_infeasible")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": self._with_hint(out)})
        return "（达到最大轮数，停止）"

    def _with_hint(self, out: str) -> str:
        """Guided recovery: append what the failure code usually calls for."""
        if self.config["recovery"] != "guided":
            return out
        try:
            code = json.loads(out).get("error")
        except (json.JSONDecodeError, AttributeError):
            return out
        return f"{out}\n提示：{RECOVERY_HINTS[code]}" if code in RECOVERY_HINTS else out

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
        async with Client(_server_params(Path(res.episode_log), self.live, self.slip, self.slip_mode,
                                         self.perception, self.scene, self.scenario)) as robot:
            tools = mcp_to_openai_tools((await robot.list_tools()).tools, HIDDEN_TOOLS)
            await self._call(robot, res, "reset_scene", {"seed": seed} if seed is not None else {})
            if record:
                await self._call(robot, res, "start_recording", {})
            scene = await self._call(robot, res, "get_scene", {})
            res.scene_before, before = json.loads(scene), res.robot_steps - 1

            await self._solve(robot, tools, goal, scene, res)

            res.scene_after, after = json.loads(await self._call(robot, res, "get_scene", {})), res.robot_steps - 1
            if record:
                saved = await self._call(robot, res, "save_recording", {"filename": record})
                self._log(res, "recording", info=saved)
        steps = [r for r in map(json.loads, Path(res.episode_log).read_text().splitlines()) if r["kind"] == "step"]
        res.truth_before, res.truth_after = steps[before]["truth"], steps[after]["truth"]
        self._log(res, "scored_steps", before=before, after=after)
        return self._finish(res, t0)

    async def _solve(self, robot: Client, tools: list[dict], goal: str, scene: str, res: RunResult) -> None:
        user = f"任务：{goal}"
        if self.config["planning"] == "upfront":
            plan = self._plan(goal, scene)
            res.planner = plan
            self._log(res, "plan", plan=plan)
            if not plan.get("feasible", True):
                res.final_text = f"规划判断无法完成：{plan.get('reason')}"
                # The planner's refusal is the harness's report: infeasible orders only count when reported.
                await self._call(robot, res, "report_infeasible", {"reason": str(plan.get("reason"))})
                return
            user += "\n计划步骤：" + "；".join(plan.get("steps", []))

        messages = [{"role": "system", "content": EXECUTOR_PROMPT}, {"role": "user", "content": user}]
        res.final_text = await self._executor(robot, tools, messages, res)

        if self.config["verification"] == "end":
            for _ in range(self.max_verify):
                after = await self._call(robot, res, "get_scene", {})
                verdict = self._verify(goal, scene, after, res.final_text)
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
                  model_calls=u.calls, prompt_tokens=u.prompt, cache_hit_rate=round(u.hit_rate, 3))
        with Path(res.trace_path).open("w") as f:
            for e in res.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        return res

