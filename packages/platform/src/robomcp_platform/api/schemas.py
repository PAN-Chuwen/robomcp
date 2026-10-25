"""Request and response bodies."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from robomcp_platform.runner import resolve_task

NAME = Field(min_length=1, max_length=200)


class Orm(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class MeOut(BaseModel):
    org_id: uuid.UUID
    org_name: str
    org_slug: str
    user_id: uuid.UUID
    email: str
    role: str
    api_key_prefix: str


class ProjectCreate(BaseModel):
    name: str = NAME


class ProjectOut(Orm):
    id: uuid.UUID
    name: str
    created_at: datetime


class Perturbations(BaseModel):
    """Environment failure injection for a task (belongs to the scenario, not the agent)."""

    model_config = ConfigDict(extra="forbid")
    slip: float = Field(default=0.0, ge=0.0, le=1.0, description="probability a placed object bounces out")
    slip_mode: Literal["immediate", "delayed"] = "immediate"
    perception: Literal["oracle", "seg-depth", "colour-depth"] = Field(
        default="oracle", description="where object positions come from: ground truth or the top RGB-D camera")
    depth_noise_m: float = Field(default=0.0, ge=0.0, le=0.02, description="per-pixel depth noise (std, metres)")
    extrinsic: tuple[float, float, float, float] = Field(
        default=(0.0, 0.0, 0.0, 0.0), description="camera calibration error: dx dy dz (m), yaw (deg)")

    @model_validator(mode="after")
    def _bounded_extrinsic(self) -> Perturbations:
        if any(abs(v) > 0.05 for v in self.extrinsic[:3]) or abs(self.extrinsic[3]) > 10:
            raise ValueError("extrinsic offset must be within 5 cm and 10 degrees")
        return self


class TaskSpec(BaseModel):
    """A task in a suite. `key` identifies it within the suite; other fields pass through to the runner.

    Validated here so a bad suite fails at creation, not in a worker that would retry it max_attempts times.
    """

    model_config = ConfigDict(extra="allow")
    key: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_.\-]+$")
    goal: str | None = None
    check: str | None = Field(default=None, description="built-in scene check; defaults to `key`")
    perturbations: Perturbations | None = None

    @model_validator(mode="after")
    def _known_check(self) -> TaskSpec:
        resolve_task({"key": self.key, **({"check": self.check} if self.check else {})})
        return self


class SuiteVersionCreate(BaseModel):
    tasks: list[TaskSpec] = Field(min_length=1)

    @field_validator("tasks")
    @classmethod
    def _unique_keys(cls, tasks: list[TaskSpec]) -> list[TaskSpec]:
        keys = [t.key for t in tasks]
        if len(set(keys)) != len(keys):
            raise ValueError("task keys must be unique within a suite version")
        return tasks


class SuiteVersionOut(Orm):
    id: uuid.UUID
    suite_id: uuid.UUID
    suite_name: str
    version: int
    content_hash: str
    tasks: list[dict[str, Any]]
    created_at: datetime


class AgentVersionCreate(BaseModel):
    name: str = NAME
    config: dict[str, Any]

    @field_validator("config")
    @classmethod
    def _harness_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        from robomcp.agent.harness import harness_config

        harness_config(config)  # mode preset and per-axis options (planning, verification, reobserve, recovery)
        for key in ("max_turns", "max_verify"):
            if key in config and not (isinstance(config[key], int) and config[key] >= 1):
                raise ValueError(f"{key} must be a positive integer")
        return config


class AgentVersionOut(Orm):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    version: int
    content_hash: str
    config: dict[str, Any]
    created_at: datetime


class ExperimentCreate(BaseModel):
    project_id: uuid.UUID
    suite_version_id: uuid.UUID
    agent_version_id: uuid.UUID
    seeds: list[int] = Field(min_length=1, max_length=10_000)
    repeats: int = Field(default=1, ge=1, le=1000)
    name: str | None = Field(default=None, max_length=200)

    @field_validator("seeds")
    @classmethod
    def _unique_seeds(cls, seeds: list[int]) -> list[int]:
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique")
        if any(not -(2**63) <= s < 2**63 for s in seeds):
            raise ValueError("seeds must fit in a signed 64-bit integer")
        return seeds


class Tally(BaseModel):
    episodes: int
    by_status: dict[str, int]
    successes: int
    scored: int = Field(description="succeeded + failed; error episodes are excluded")
    success_rate: float | None
    wilson_95: tuple[float, float]


class TaskTally(Tally):
    task_key: str


class PassK(BaseModel):
    k: int
    value: float = Field(description="mean over (task, seed) groups of C(c, k) / C(n, k)")
    groups: int


class Results(Tally):
    per_task: list[TaskTally]
    pass_k: list[PassK]


class PairCounts(BaseModel):
    both: int
    only_baseline: int
    only_candidate: int
    neither: int


class TaskComparison(PairCounts):
    task_key: str


class ComparisonOut(PairCounts):
    baseline_id: uuid.UUID
    candidate_id: uuid.UUID
    same_suite_version: bool = Field(description="pairs are only like-for-like when both ran the same tasks")
    pairs: int
    unpaired: int = Field(description="(task, seed, repeat) cells scored in only one of the two experiments")
    p_value: float = Field(description="two-sided exact McNemar on the discordant pairs")
    verdict: Literal["regression", "improvement", "no_significant_difference"]
    per_task: list[TaskComparison]


class ExperimentOut(Orm):
    id: uuid.UUID
    project_id: uuid.UUID
    suite_version_id: uuid.UUID
    agent_version_id: uuid.UUID
    name: str | None
    seeds: list[int]
    repeats: int
    status: str
    created_at: datetime
    finished_at: datetime | None
    results: Results


class EpisodeOut(Orm):
    id: uuid.UUID
    experiment_id: uuid.UUID
    task_key: str
    seed: int
    repeat_index: int
    status: str
    attempts: int
    claimed_by: str | None
    heartbeat_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None
    success: bool | None
    metrics: dict[str, Any] | None
    trace_uri: str | None
    episode_log_uri: str | None
    error: str | None


class EpisodePage(BaseModel):
    items: list[EpisodeOut]
    total: int
    limit: int
    offset: int
