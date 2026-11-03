"""Motion primitives: the deterministic controllers behind the robot's motion tools (robomcp.server.tools).

A primitive is a generator `fn(sim, arm, *args) -> Steps`. It sets the arm's controls and yields once per physics
step it needs, so the lockstep scheduler can move several arms on one clock; it returns its result or raises
SkillError with a failure code. Primitives aim at what perception reports (sim.perceived_state), never at ground
truth, and use only the simulator's public methods. A scenario's scripted disturbances (a placement that slips, a
co-worker, an item sliding back) belong to the world (sim.after_place_steps), not to the motion.

Why they sit below MCP and not in a harness: they run a closed loop at every physics step (contacts, stall
detection), which an LLM round trip cannot; every harness must share the same ones, or a score difference could come
from a better grasp instead of a better decision; and the truth record, replay and safety gate wrap them server-side.

Robotics papers (SayCan, Code as Policies) call these "skills". Here "skill" keeps its Claude Code meaning: a
procedure for the model, on the harness side. Job.skill and SkillError keep the old word because it appears in
logged messages.
"""

from __future__ import annotations

from robomcp.robot.primitives import drawer, motion, pick_place, rake, weigh

PRIMITIVES = {
    "move_to": motion.move_to, "set_gripper": motion.set_gripper, "go_home": motion.go_home,
    "look_pose": motion.look_pose,
    "pick": pick_place.pick, "place": pick_place.place, "place_in_tray": pick_place.place_in_tray,
    "place_on": pick_place.place_on,
    "weigh": weigh.weigh,
    "grip_handle": drawer.grip_handle, "pull": drawer.pull, "release": drawer.release,
    "rake": rake.rake,
}
# What an arm gripping a drawer handle may still do; anything else would drag the drawer (SkillError holding_handle).
WHILE_GRIPPING_HANDLE = frozenset({"pull", "release", "set_gripper", "grip_handle"})
