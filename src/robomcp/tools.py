"""The robot's tool catalogue: every MCP tool the server offers and, for motion tools, the motion primitive behind it.

Terms. A *tool* is what the model calls: a name and arguments (the MCP schema is the tool function in server.py). A
*motion primitive* (robomcp.robot.primitives) is the deterministic controller that carries a motion tool out on an arm: IK,
approach, grasp, stall detection. A *skill* in the Claude Code sense (a procedure for the model, loaded when needed)
belongs to the harness, above the tools; nothing here.

Why a catalogue: before it, one tool was described in six places (the simulator's skill set and handle rule, the
server's skill table, optional arguments and reported values, the safety gate's list, three sets in the harness), and
adding `rake` touched every one. Now the server, the safety gate and the harness read the facts below. Pure Python:
importing it pulls in no simulator.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    name: str
    primitive: str | None = None  # motion tools: the robomcp.robot.primitives entry that runs it; None: the server answers
    args: tuple[str, ...] = ()  # tool arguments handed to the primitive, in this order
    optional: tuple[str, ...] = ()  # handed over by keyword, only when given (absent from the logged args otherwise)
    gated: bool = False  # carries free coordinates: the safety gate checks them before anything moves
    multi_arm: bool = False  # exists for two-arm scenes; a harness hides it with one arm (single-arm evals stay as they were)
    arm: bool = True  # takes `arm`: which arm moves, or (for tools that move nothing) which agent is calling
    reports: str | None = None  # an extra result field holding the primitive's return value


CATALOGUE = [
    # motion tools, in the order the server has always listed them (run_parallel's error message names them so)
    Tool("pick", "pick", ("object_name",)),
    Tool("place_in_tray", "place_in_tray", optional=("tray",)),
    Tool("place_at", "place", ("x", "y"), gated=True),
    Tool("move_to", "move_to", ("x", "y", "z"), gated=True),
    Tool("set_gripper", "set_gripper", ("open",)),
    Tool("go_home", "go_home"),
    Tool("park", "look_pose", multi_arm=True),
    Tool("place_on", "place_on", ("object_name",), multi_arm=True),
    Tool("weigh", "weigh", multi_arm=True, reports="grams"),
    Tool("grip_handle", "grip_handle", ("drawer",), multi_arm=True),
    Tool("pull", "pull", ("dx", "dy"), gated=True, multi_arm=True),
    Tool("release", "release", multi_arm=True),
    Tool("rake", "rake", ("object_name",), multi_arm=True),
    # answered by the server: observation, the agent's report, and the agent's side of the lockstep clock
    Tool("get_scene"),
    Tool("report_infeasible"),
    Tool("wait", multi_arm=True),
    Tool("end_agent"),
    Tool("run_parallel", arm=False),
    # outside an episode's actions: rendering, recording, reset
    Tool("look", arm=False),
    Tool("reset_scene", arm=False),
    Tool("start_recording", arm=False),
    Tool("save_recording", arm=False),
]
TOOLS = {t.name: t for t in CATALOGUE}
MOTION_TOOLS = tuple(t.name for t in CATALOGUE if t.primitive)  # run on an arm through a primitive; take time
GATED_TOOLS = frozenset(t.name for t in CATALOGUE if t.gated)
MULTI_ARM_TOOLS = frozenset(t.name for t in CATALOGUE if t.multi_arm)
ARM_TOOLS = frozenset(t.name for t in CATALOGUE if t.arm)
