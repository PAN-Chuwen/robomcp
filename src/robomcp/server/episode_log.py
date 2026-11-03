"""The environment's own record of an episode, and the fingerprint that says which environment wrote it.

Problem it solves: if scoring and replay read the agent's account of what happened, an agent could claim success,
and a run could never be checked later. So the environment writes one line per tool call: what the agent was shown
(observation), what was true (truth), the motion it caused (poses), and ground-truth events (contacts, IK residual).
Scoring, replay and the web read this file, never the agent's trace.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco

from robomcp.robot.sim import MODEL_DIR, POSE_EVERY, TabletopSim

PKG = Path(__file__).resolve().parents[1]  # src/robomcp
# Code that decides what the environment does (globs under src/robomcp): a change here can change a replay.
ENV_SOURCES = ["robot/**/*.py", "server/**/*.py"]


def _digest(paths: list[Path], root: Path | None = None) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update((str(p.relative_to(root)) if root else p.name).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def environment_fingerprint() -> dict:
    """What a replay must match to reproduce an episode: model files, environment code, physics engine."""
    return {"model": _digest(sorted(p for p in MODEL_DIR.rglob("*") if p.is_file())),
            "code": _digest(sorted(p for pattern in ENV_SOURCES for p in PKG.glob(pattern)), PKG),
            "mujoco": mujoco.__version__}


class EpisodeLog:
    """Written by the environment, not the agent, so scoring and replay never depend on the agent's account,
    and an external agent cannot leak or fake ground truth."""

    def __init__(self, path: Path, sim: TabletopSim) -> None:
        self.path, self.sim, self.steps = path, sim, 0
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
        sim = self.sim
        self._write({"kind": "step", "step": self.steps, "tool": tool, "args": args,
                     **{k: v for k, v in meta.items() if v is not None},
                     "observation": observation, "truth": sim.truth(), "poses": sim.take_pose_frames(),
                     "events": sim.take_events()})
        self.steps += 1
