"""Skeletons: the shape of the agent's loop. A harness is one skeleton plus plugins (robomcp.agent.plugins).

Each is `async (harness, robot, tools, goal, scene, res) -> None` and leaves `res.final_text` set; robot calls go
through `harness._call`, so step numbers keep matching the episode log. Model-facing prompts go through
`harness._with_memory` (frozen lessons); verifiers judge from facts and do not.

- classic: one executor loop (the only one plugins attach to fully).
- hierarchical: subtasks, each its own short executor loop (sub-loop plugins attach).
- code, world_model: no tool loop; code drives the robot.
- central_critique, dialog, dag: two arms; code drives the loop, model calls propose.
"""

from robomcp.agent.skeletons.central_critique import solve_central_critique
from robomcp.agent.skeletons.classic import solve_classic
from robomcp.agent.skeletons.code import solve_code
from robomcp.agent.skeletons.dag import solve_dag
from robomcp.agent.skeletons.dialog import solve_dialog
from robomcp.agent.skeletons.hierarchical import solve_hierarchical
from robomcp.agent.skeletons.world_model import solve_world_model

SKELETONS = {"classic": solve_classic, "hierarchical": solve_hierarchical, "code": solve_code,
             "world_model": solve_world_model, "central_critique": solve_central_critique, "dialog": solve_dialog,
             "dag": solve_dag}
