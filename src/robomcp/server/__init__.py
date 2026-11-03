"""The MCP boundary between the agent (above) and the robot (below).

- tools.py: the catalogue, what every tool is (its motion primitive and arguments). Pure Python: an agent can import
  it without starting a simulator, which is why this __init__ imports nothing.
- app.py: the MCP server and its tool functions (each one's signature and docstring are the schema the model sees).
- clock.py: the lockstep clock; how one call is carried out and when physics may advance.
- env.py: Env, what the tools act on: the simulator, its clock, the episode log.
- episode_log.py: the environment's own record of each call (observation + truth), and its code fingerprint.

Run: `python -m robomcp.server` (stdio).
"""
