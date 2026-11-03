"""Disturbances: the scenario's scripted trouble, applied by the world, never by the motions.

Problem it solves: in an ideal simulator every harness scored 10/10 and evals could not tell them apart. Real cells
fail silently (a part bounces out after the gripper reported success) and change under the robot (a co-worker takes
an item back out). These are injected here, seeded, so the same seed and the same actions reproduce the same failure:
- slip: a placed object bounces out of the tray, now ("immediate") or before the next call ("delayed");
- co-worker: after the n-th packed item, the first one is taken back out;
- slide back (two-arm relay_slip): the n-th item put down on the table slides out of the partner's reach.
"""

from __future__ import annotations

import mujoco
import numpy as np

from robomcp.robot.sim.scheduler import Scheduler
from robomcp.robot.sim.types import Arm, Steps

# setup.slide_back (relay_slip): the staged item slides at least 4 cm toward the arm that put it down and on until it
# is this far from the other arm's base, just outside its 0.35 m ring, so the partner's pick fails as unreachable.
SLIDE_MIN_M, SLIDE_OUT_M, SLIDE_KEEP_M = 0.04, 0.37, 0.15


class Disturbances(Scheduler):
    def after_place_steps(self, held: str, arm: Arm) -> Steps:
        """Called by a placing motion once it has let go of `held`: count it for slide_back, and draw the slip."""
        if (slide := self.setup.get("slide_back")) and not self.object_state(held).in_tray:
            self._table_places += 1
            if self._table_places == slide.get("after", 1):
                self._pending_slide = (held, arm.key)
        if self.slip and self._rng.random() < self.slip:
            if self.slip_mode == "delayed":
                self._pending_bounce = held
            else:
                yield from self._bounce_out_steps(held)

    def note_packed(self, held: str) -> None:
        """Called once `held` is in a tray: the co-worker takes the first packed item back after the n-th."""
        self._packed.append(held)
        if self.coworker_after and len(self._packed) == self.coworker_after:
            self._pending_coworker = self._packed[0]

    def settle_pending(self) -> None:
        """Apply a delayed silent failure or the co-worker's move before the next observation or action."""
        if self._pending_bounce:
            name, self._pending_bounce = self._pending_bounce, None
            self._bounce_out(name)
        if self._pending_coworker:
            name, self._pending_coworker = self._pending_coworker, None
            if self.object_state(name).in_tray:
                self._bounce_out(name)
                self._events["coworker_moved"] = name
        if self._pending_slide:
            (name, by), self._pending_slide = self._pending_slide, None
            self._slide_back(name, by)

    def _slide_back(self, name: str, by: str) -> None:
        """Move `name` along the table toward arm `by`'s base: at least SLIDE_MIN_M, and on until it is SLIDE_OUT_M
        from every other arm's base and 3 cm clear of other objects (never nearer than SLIDE_KEEP_M to `by`'s base)."""
        p = np.array(self.object_state(name).position[:2])
        home = self.arms[by].base[:2]
        others = [a.base[:2] for k, a in self.arms.items() if k != by]
        objs = [np.array(self.object_state(n).position[:2]) for n in self.objects if n != name]
        d = (home - p) / max(float(np.linalg.norm(home - p)), 1e-9)
        q = p.copy()
        for _ in range(200):  # 5 mm a step, at most 1 m
            far = all(np.linalg.norm(q - o) >= SLIDE_OUT_M for o in others)
            clear = all(np.linalg.norm(q - o) >= 0.03 for o in objs)
            if (np.linalg.norm(q - p) >= SLIDE_MIN_M and far and clear) or np.linalg.norm(q + 0.005 * d - home) < SLIDE_KEEP_M:
                break
            q = q + 0.005 * d
        joint = self.model.joint(self.model.body(name).jntadr[0])
        self.data.qpos[joint.qposadr[0] : joint.qposadr[0] + 2] = q
        self.data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        self._events["slid"] = {"object": name, "from": np.round(p, 4).tolist(), "to": np.round(q, 4).tolist()}
        if len(self.arms) == 1:
            self._settle(60)
        else:  # as _bounce_out: an instant call must not advance time; the object settles on the shared clock
            self.start_world("settle", self.settle_steps(60))

    def _bounce_out_steps(self, name: str) -> Steps:
        """Silent failure: move the just-placed object off the tray; the caller is not told."""
        self._teleport_out(name)
        yield from self.settle_steps(60)

    def _teleport_out(self, name: str) -> None:
        tray = self.data.xpos[self.model.body(self.tray_name).id]
        adr = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
        others = [self.object_state(n).position for n in self.objects if n != name]
        # 7 cm past the tray centre: just outside the 8 cm tray, as before (old episodes replay the same); for a
        # wider tote, 3 cm past its wall (at its centre + 7 cm the 14 cm tote's wall is where the item landed).
        x = tray[0] + max(0.07, self.tray_half + 0.03)
        y = tray[1] - 0.02
        while any(np.hypot(x - p[0], y - p[1]) < 0.03 for p in others):
            y -= 0.035
        self.data.qpos[adr : adr + 7] = [x, y, self.half_height(name), 1, 0, 0, 0]
        self.data.qvel[self.model.joint(self.model.body(name).jntadr[0]).dofadr[0] : ][:6] = 0
        mujoco.mj_forward(self.model, self.data)

    def _bounce_out(self, name: str) -> None:
        if len(self.arms) == 1:
            self._drive(self._bounce_out_steps(name))
            return
        # Several arms: others may be frozen mid-motion on the shared clock, and the caller may be an instant call
        # (get_scene) that must not advance time. Move the object now; it settles on the clock with everything else.
        self._teleport_out(name)
        self.start_world("settle", self.settle_steps(60))
