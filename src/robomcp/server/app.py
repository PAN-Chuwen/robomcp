"""The MCP server: the robot's tools, as the model sees them.

Each tool function is the tool's MCP schema (its signature and docstring) and hands the call to the lockstep clock
(robomcp.server.clock), which runs it on the simulator and writes the episode log. What every tool is (its motion
primitive, arguments, safety gate) is listed in robomcp.server.tools.

Transport: the MCP SDK (v2) runs every incoming request in its own task, on the event loop's thread, so several
requests on one session are served concurrently and a tool coroutine waiting on the clock does not block the
others. Over stdio a server has exactly one session, so agents sharing a cell share one client and issue
concurrent `call_tool`s; the JSON-RPC ids keep the replies apart (tests/test_multi_arm_server.py).

Cell tools (place_on, weigh, grip_handle, pull, release, rake; place_in_tray's `tray`) are tools in every scene and
run through the clock like pick; the harness offers them to the model only in scenes with several arms, so a
single-arm tool list (and its episode logs) stay as they were. weigh answers `grams` as well as the message.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as PILImage
from pydantic import Field

from robomcp.robot.layouts import reset_layout
from robomcp.robot.sim import TabletopSim
from robomcp.server.clock import Clock  # noqa: F401  (re-exported: tests and replay build fresh clocks)
from robomcp.server.env import Env
from robomcp.server.episode_log import EpisodeLog, environment_fingerprint  # noqa: F401  (re-exported)

OUT_DIR = Path(__file__).resolve().parents[3] / "out"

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
# Tools are async on purpose: they then run on the event-loop (main) thread, which owns
# MuJoCo's OpenGL context. Sync tools would run in worker threads and rendering would hang.
env = Env(TabletopSim())
if _log_path := os.environ.get("ROBOMCP_EPISODE_LOG"):
    env.open_log(Path(_log_path))


ARM_DOC = ("Which arm: 'a', 'b', ... (scenes with one arm only have 'a'). For tools that move nothing it names "
           "the calling agent: any arm it controls.")
Arm = Annotated[str, Field(description=ARM_DOC)]


@server.tool()
async def get_scene(arm: Arm = "a") -> dict:
    """Perceived object positions, whether each object is in the tray, its horizontal distance to the tray, tray position, and gripper state (holding: whether the gripper is closed on something). With a camera, the arm first rises out of the camera's view; objects the camera cannot see are not listed."""
    return await env.clock.call("get_scene", {"arm": arm})


@server.tool()
async def look(camera: str = "overview") -> Image:
    """Render the scene. camera: 'overview' (angled view) or 'top' (bird's-eye)."""
    start = env.sim.step_count
    if len(env.sim.arms) == 1:
        env.sim.settle_pending()
    out = Image(data=env.sim.render_png(None if camera == "overview" else camera), format="png")
    env.record("look", {"camera": camera}, out, start_step=start, end_step=env.sim.step_count)
    return out


@server.tool()
async def pick(object_name: str, arm: Arm = "a") -> dict:
    """Grasp an object (on the table or in the tray) with a top-down grasp and lift it. Fails if already holding something."""
    return await env.clock.call("pick", {"object_name": object_name, "arm": arm})


TRAY_DOC = ("Scenes with several trays or totes: which one, by name (get_scene lists `trays`); empty: the "
            "scene's first tray.")


@server.tool()
async def place_in_tray(arm: Arm = "a", tray: Annotated[str, Field(description=TRAY_DOC)] = "") -> dict:
    """Put the held object into the tray and release it."""
    # A plain string (no null in the schema, which some function-calling APIs reject); "" is left out of the args.
    return await env.clock.call("place_in_tray", {"arm": arm, "tray": tray} if tray else {"arm": arm})


@server.tool()
async def place_at(x: float, y: float, arm: Arm = "a") -> dict:
    """Put the held object down on the table at (x, y) and release it."""
    return await env.clock.call("place_at", {"x": x, "y": y, "arm": arm})


@server.tool()
async def move_to(x: float, y: float, z: float, arm: Arm = "a") -> dict:
    """Move the gripper tip to (x, y, z), pointing straight down."""
    return await env.clock.call("move_to", {"x": x, "y": y, "z": z, "arm": arm})


@server.tool()
async def set_gripper(open: bool, arm: Arm = "a") -> dict:
    """Open (true) or close (false) the gripper."""
    return await env.clock.call("set_gripper", {"open": open, "arm": arm})


@server.tool()
async def go_home(arm: Arm = "a") -> dict:
    """Return the arm to its rest pose."""
    return await env.clock.call("go_home", {"arm": arm})


@server.tool()
async def place_on(object_name: str, arm: Arm = "a") -> dict:
    """Set the held object down on top of another object (or the top of a stack), carried over it high enough to clear the stack, and release it. Fails with invalid_target when object_name is the object in the gripper."""
    return await env.clock.call("place_on", {"object_name": object_name, "arm": arm})


@server.tool()
async def weigh(arm: Arm = "a") -> dict:
    """Hold the gripped object still and estimate its mass from the arm's joint torques; answers `grams` (a few grams of sensor noise, reads ~5% low). The load must be at least 0.25 m from this arm's base (too_close_to_weigh otherwise: move_to farther out first)."""
    return await env.clock.call("weigh", {"arm": arm})


@server.tool()
async def grip_handle(drawer: str, arm: Arm = "a") -> dict:
    """Close the gripper on a drawer's handle post (get_scene lists `drawers`: handle position, how far open, which way it opens) and hold it. While gripping, the arm can only pull, release or set_gripper (holding_handle otherwise)."""
    return await env.clock.call("grip_handle", {"drawer": drawer, "arm": arm})


@server.tool()
async def pull(dx: float, dy: float, arm: Arm = "a") -> dict:
    """Move the gripped drawer handle (dx, dy) metres in a straight line (world frame, at most 0.10 m), e.g. along the drawer's opens_toward to open it. The drawer stays open only while the handle is held."""
    return await env.clock.call("pull", {"dx": dx, "dy": dy, "arm": arm})


@server.tool()
async def release(arm: Arm = "a") -> dict:
    """Let go of the gripped drawer handle and lift clear of it; a spring drawer then shuts."""
    return await env.clock.call("release", {"arm": arm})


@server.tool()
async def rake(object_name: str, arm: Arm = "a") -> dict:
    """Take the rake from its rack, pull an object that is out of reach in toward this arm's base until it can be picked, and put the rake back. Fails with in_reach when the object can already be picked."""
    return await env.clock.call("rake", {"object_name": object_name, "arm": arm})


@server.tool()
async def park(arm: Arm = "a") -> dict:
    """Raise the arm upright over its base, out of the other arm's way and the camera's view (keeps holding whatever it holds)."""
    return await env.clock.call("park", {"arm": arm})


@server.tool()
async def wait(seconds: float, arm: Arm = "a") -> dict:
    """Let `seconds` of simulated time pass (0-60) while the other arms keep moving, then return the scene."""
    return await env.clock.call("wait", {"seconds": seconds, "arm": arm})


@server.tool()
async def end_agent(arm: Arm = "a") -> dict:
    """Harness only: the agent controlling `arm` is finished; it no longer holds the clock."""
    return await env.clock.call("end_agent", {"arm": arm})


@server.tool()
async def run_parallel(calls: list[dict[str, Any]]) -> dict:
    """Harness only: start several skill calls of one agent ({tool, args}, args with `arm`) at the same step and return when all have finished."""
    return await env.clock.call("run_parallel", {"calls": calls})


@server.tool()
async def reset_scene(seed: int | None = None, groups: list[list[str]] | None = None) -> dict:
    """Reset the arm and scatter the cubes. With a seed, cube positions are randomized reproducibly (the two-arm task scenes use their own seeded layouts). groups: the arms each agent controls (default: one agent, every arm)."""
    args = {"seed": seed, "groups": groups}
    try:
        env.clock.configure(groups)
    except ValueError as e:
        out = {"ok": False, "message": str(e), "error": "invalid_args"}
        env.record("reset_scene", args, out, start_step=env.sim.step_count, end_step=env.sim.step_count, rejected=True)
        return out
    layout = reset_layout(env.sim.scene, seed, env.sim.objects, env.sim.setup)
    env.sim.reset(layout, seed=seed)
    out = env.result(True, "scene reset")
    env.record("reset_scene", args, out, start_step=0, end_step=env.sim.step_count)
    return out


@server.tool()
async def report_infeasible(reason: str, arm: Arm = "a") -> dict:
    """Report that the task (or part of it) cannot be done, and why. Use it instead of giving up silently."""
    return await env.clock.call("report_infeasible", {"reason": reason, "arm": arm})


@server.tool()
async def start_recording() -> dict:
    """Start recording frames of every subsequent motion."""
    env.sim.frames.clear()
    env.sim.record = True
    out = {"ok": True}
    env.record("start_recording", {}, out, start_step=env.sim.step_count, end_step=env.sim.step_count)
    return out


@server.tool()
async def save_recording(filename: str = "demo.gif") -> dict:
    """Stop recording and save the frames as a GIF under the project's out/ directory."""
    env.sim.record = False
    args = {"filename": filename}
    if not env.sim.frames:
        out = {"ok": False, "message": "no frames recorded"}
        env.record("save_recording", args, out, start_step=env.sim.step_count, end_step=env.sim.step_count)
        return out
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / Path(filename).name
    frames = [PILImage.fromarray(f).resize((480, 360)) for f in env.sim.frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    out = {"ok": True, "path": str(path), "frames": len(frames)}
    env.record("save_recording", args, out, start_step=env.sim.step_count, end_step=env.sim.step_count)
    return out


def main() -> None:
    server.run("stdio")

