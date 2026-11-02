"""MCP server exposing the SO-101 tabletop simulation as robot tools."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import os
import random
from pathlib import Path

import mujoco

from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as PILImage

from robomcp import safety
from robomcp.sim import MODEL_DIR, POSE_EVERY, SkillError, TabletopSim

OUT_DIR = Path(__file__).resolve().parents[2] / "out"

server = MCPServer(
    name="robomcp",
    instructions=(
        "Controls an SO-101 robot arm on a tabletop (MuJoCo simulation). "
        "Coordinates are metres in the robot base frame: +x forward, +y to the robot's left, z up; "
        "the table surface is z=0. Call get_scene before acting and again after each skill to verify "
        "the result. Prefer pick + place_in_tray over raw move_to."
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
                     "pose_hz": round(1 / (POSE_EVERY * sim.model.opt.timestep))}, mode="w")

    def _write(self, record: dict, mode: str = "a") -> None:
        with self.path.open(mode) as f:  # one line per call, flushed, so a crashed episode keeps its steps
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def step(self, tool: str, args: dict, observation: object) -> None:
        if not isinstance(observation, (dict, list, str, int, float, bool, type(None))):
            observation = f"<{type(observation).__name__}>"  # images are not logged
        # poses: the motion this call produced, for the 3D replay ([t, 7 numbers per pose_bodies entry] per frame);
        # events: ground-truth contacts, IK residual and joint tracking error during the call (sim.take_events)
        self._write({"kind": "step", "step": self.steps, "tool": tool, "args": args, "observation": observation,
                     "truth": sim.truth(), "poses": sim.take_pose_frames(), "events": sim.take_events()})
        self.steps += 1


_log_path = os.environ.get("ROBOMCP_EPISODE_LOG")
episode: EpisodeLog | None = EpisodeLog(Path(_log_path)) if _log_path else None


def recorded(fn):
    """Log every call of a tool to the episode log, if one is configured."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        out = await fn(*args, **kwargs)
        if episode:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            episode.step(fn.__name__, json.loads(json.dumps(bound.arguments)), json.loads(json.dumps(out))
                         if isinstance(out, dict) else out)
        return out

    return wrapper


def _result(ok: bool, message: str, error: str | None = None) -> dict:
    """`error` is a failure code (see SkillError, plus gate_blocked) when ok is false."""
    return {"ok": ok, "message": message, "error": error, "scene": sim.observe()}


def _gated(tool: str, args: dict, fn, *fn_args) -> dict:
    """Run a command with free coordinates only if the safety gate allows it."""
    reason = safety.check(tool, args)
    if reason:
        sim.settle_pending()
        return {**_result(False, f"blocked by safety gate: {reason}", "gate_blocked"), "blocked": True}
    return _run(fn, *fn_args)


def _run(fn, *args) -> dict:
    sim.settle_pending()
    try:
        out = fn(*args)
    except SkillError as e:
        return _result(False, str(e), e.code)
    return _result(out is not False, "done" if out is not False else "skill finished but the check failed")


@server.tool()
@recorded
async def get_scene() -> dict:
    """Perceived object positions, whether each object is in the tray, its horizontal distance to the tray, tray position, and gripper state (holding: whether the gripper is closed on something). With a camera, the arm first rises out of the camera's view; objects the camera cannot see are not listed."""
    sim.settle_pending()
    if sim.perception.name != "oracle":
        sim.look_pose()
    return sim.observe()


@server.tool()
@recorded
async def look(camera: str = "overview") -> Image:
    """Render the scene. camera: 'overview' (angled view) or 'top' (bird's-eye)."""
    sim.settle_pending()
    return Image(data=sim.render_png(None if camera == "overview" else camera), format="png")


@server.tool()
@recorded
async def pick(object_name: str) -> dict:
    """Grasp an object (on the table or in the tray) with a top-down grasp and lift it. Fails if already holding something."""
    return _run(sim.pick, object_name)


@server.tool()
@recorded
async def place_in_tray() -> dict:
    """Put the held object into the tray and release it."""
    return _run(sim.place_in_tray)


@server.tool()
@recorded
async def place_at(x: float, y: float) -> dict:
    """Put the held object down on the table at (x, y) and release it."""
    return _gated("place_at", {"x": x, "y": y}, sim.place, x, y)


@server.tool()
@recorded
async def move_to(x: float, y: float, z: float) -> dict:
    """Move the gripper tip to (x, y, z), pointing straight down."""
    return _gated("move_to", {"x": x, "y": y, "z": z}, sim.move_to, x, y, z)


@server.tool()
@recorded
async def set_gripper(open: bool) -> dict:
    """Open (true) or close (false) the gripper."""
    return _run(sim.set_gripper, open)


@server.tool()
@recorded
async def go_home() -> dict:
    """Return the arm to its rest pose."""
    return _run(sim.go_home)


@server.tool()
@recorded
async def reset_scene(seed: int | None = None) -> dict:
    """Reset the arm and scatter the cubes. With a seed, cube positions are randomized reproducibly."""
    layout = None
    if seed is not None and sim.scene == "kitting":
        layout = _cluttered_layout(random.Random(seed))
    elif seed is not None and sim.scene == "clutter":
        layout = _obstructed_layout(random.Random(seed), sim.setup)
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
    return _result(True, "scene reset")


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
@recorded
async def report_infeasible(reason: str) -> dict:
    """Report that the task (or part of it) cannot be done, and why. Use it instead of giving up silently."""
    sim.settle_pending()
    sim.reported_infeasible = reason
    return _result(True, "reported")


@server.tool()
@recorded
async def start_recording() -> dict:
    """Start recording frames of every subsequent motion."""
    sim.frames.clear()
    sim.record = True
    return {"ok": True}


@server.tool()
@recorded
async def save_recording(filename: str = "demo.gif") -> dict:
    """Stop recording and save the frames as a GIF under the project's out/ directory."""
    sim.record = False
    if not sim.frames:
        return {"ok": False, "message": "no frames recorded"}
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / Path(filename).name
    frames = [PILImage.fromarray(f).resize((480, 360)) for f in sim.frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    return {"ok": True, "path": str(path), "frames": len(frames)}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
