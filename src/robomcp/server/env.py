"""Env: what the tools act on. One simulator, its lockstep clock, and the episode log (None: not logging).

Problem it solves: the server used to keep these as three module globals that every function read, so it could not
be split into files, and tests and replay had to monkeypatch the module (`server.sim = ...`). Now the state is one
object: the tool functions, the clock and the log all reach it through `env`, and a test or a replay swaps
`env.sim` / `env.clock` / `env.episode` on that object.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from robomcp.robot.sim import TabletopSim
from robomcp.server.clock import Clock
from robomcp.server.episode_log import EpisodeLog


class Recorder(Protocol):
    """Anything that takes one record per tool call: the EpisodeLog, or replay's capture."""

    def step(self, tool: str, args: dict, observation: object, **meta: Any) -> None: ...


class Env:
    def __init__(self, sim: TabletopSim) -> None:
        self.sim = sim
        self.clock = Clock(self)
        self.episode: Recorder | None = None

    def open_log(self, path: Path) -> EpisodeLog:
        """Start writing the episode log for the current simulator."""
        log = EpisodeLog(path, self.sim)
        self.episode = log
        return log

    def record(self, tool: str, args: dict, out: object, **meta: Any) -> None:
        """One line in the episode log (if one is open): the call, what the agent got back, and (written by the log)
        the truth after it."""
        if self.episode:
            self.episode.step(tool, json.loads(json.dumps(args)),
                              json.loads(json.dumps(out)) if isinstance(out, dict) else out, **meta)

    def result(self, ok: bool, message: str, error: str | None = None) -> dict:
        """A tool's answer: `error` is a failure code (SkillError's, or gate_blocked, ...) when ok is false; the
        scene is what the agent observes now."""
        return {"ok": ok, "message": message, "error": error, "scene": self.sim.observe()}
