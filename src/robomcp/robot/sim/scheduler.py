"""Scheduler: several arms on one physics clock.

Problem it solves: with two arms, motions must overlap in simulated time (a handover, both arms packing at once),
yet a run must be reproducible step for step. So a motion is a step generator, and `advance` ticks every running
one by one step, in start order, then steps physics once. The same motions started at the same steps give the same
trajectories, whatever the wall clock does. The server's Clock (robomcp.server) decides when `advance` may run.
"""

from __future__ import annotations

from typing import Any, Literal

from robomcp.robot import primitives
from robomcp.robot.sim.control import Control
from robomcp.robot.sim.types import Arm, Job, SkillError, Steps


class Scheduler(Control):
    @property
    def jobs(self) -> list[Job]:
        """Motions still running, in start order."""
        return list(self._jobs)

    def start(self, arm: str, skill: str, *args: Any, **kwargs: Any) -> Job:
        """Start the motion primitive `skill` (robomcp.robot.primitives: pick, place, place_in_tray, move_to, ...) on `arm`
        at the current step. Nothing moves until `advance`; jobs started before the same `advance` move together.
        One job per arm: starting another on a busy arm raises SkillError `arm_busy`."""
        a = self._arm(arm)
        make = primitives.PRIMITIVES.get(skill)
        if make is None:
            raise ValueError(f"unknown skill {skill!r}: {sorted(primitives.PRIMITIVES)}")
        self._check_handle(a, skill)
        return self._add_job(a, skill, args, make(self, a, *args, **kwargs))

    def start_world(self, name: str, steps: Steps) -> Job:
        """Start motion that belongs to no arm (a timer, an object settling after an injected failure) on the shared
        clock: it ticks with the arms' jobs and never makes an arm busy. Its `arm` is ""."""
        job = Job("", name, (), self.step_count, steps)
        self._jobs.append(job)
        return job

    @staticmethod
    def _check_handle(arm: Arm, skill: str) -> None:
        if arm.handle and skill not in primitives.WHILE_GRIPPING_HANDLE:
            raise SkillError(f"arm {arm.key} is gripping the {arm.handle} handle: {skill} would drag it; release it "
                             "first (or pull)", "holding_handle")

    def _add_job(self, arm: Arm, skill: str, args: tuple, steps: Steps) -> Job:
        busy = next((j for j in self._jobs if j.arm == arm.key), None)
        if busy is not None:
            steps.close()
            raise SkillError(f"arm {arm.key} is busy: {busy.skill} started at step {busy.start_step} is still "
                             "running", "arm_busy")
        job = Job(arm.key, skill, args, self.step_count, steps)
        self._jobs.append(job)
        return job

    def advance(self, until: Job | Literal["any", "all"] = "any", max_steps: int | None = None) -> list[Job]:
        """Run the lockstep clock: each tick advances every running job by one step (in start order), then steps
        physics once. Stops when `until` finishes ("any": the first job to finish; "all": every job), or after
        `max_steps` physics steps; with no job running and `max_steps` given, time just passes. Returns the jobs
        that finished, each with its result or SkillError. Deterministic: the same jobs started at the same steps
        give the same trajectories."""

        def reached() -> bool:
            if isinstance(until, Job):
                return until.done
            return bool(finished) if until == "any" else not self._jobs

        finished: list[Job] = []
        if not self._jobs:  # nothing running: time just passes
            for _ in range(max_steps or 0):
                self._physics_step()
            return finished
        stepped = 0
        while self._jobs and not reached() and (max_steps is None or stepped < max_steps):
            for job in list(self._jobs):
                try:
                    next(job.steps)
                    continue  # this job has set its controls for the coming physics step
                except StopIteration as done:
                    job.result = done.value
                except SkillError as e:
                    job.error = e
                job.done, job.end_step = True, self.step_count
                self._jobs.remove(job)
                finished.append(job)
                self._check_rules()
            if self._jobs:  # every job still running set its controls this tick and needs the step
                self._physics_step()
                stepped += 1
        return finished

    def _run(self, arm: Arm, skill: str, steps: Steps) -> Any:
        """A synchronous call. While other arms are moving under the scheduler it joins them on the shared clock (and
        waits for this motion only); otherwise it runs alone."""
        try:
            self._check_handle(arm, skill)
        except SkillError:
            steps.close()
            raise
        try:
            if self._jobs:
                job = self._add_job(arm, skill, (), steps)
                self.advance(until=job)
                return job.outcome()
            return self._drive(steps)
        finally:
            self._check_rules()
