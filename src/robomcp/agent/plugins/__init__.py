"""Harness plugins: code attached to the executor loop's hook points (robomcp.agent.loop).

A harness is one skeleton (the shape of the loop: classic, hierarchical, world_model, ...) plus a set of plugins
that can be switched on independently. Each plugin is a class with any of these methods:

    before_loop(run, messages) -> str | None   once, before the first loop; a string ends the run with that text
    before_model(run, messages)                before every model call (may rewrite messages: compaction)
    after_tool(run, name, args, out) -> str    after every robot tool result; returns the (annotated) result
    before_done(run) -> str | None             the model says it is done; a string sends it back to work
    after_loop(run) -> str | None              the loop ended; a string runs it again with a fresh turn budget

plus `tools` (extra tools it offers the model), `handle(run, name, args)` (answers them), `note` (text added to the
executor's system prompt), `extra_turns`, and `in_subloops` (also attached to the short loops a skeleton runs for
subtasks or delegates). Hook points are the same idea as Claude Code's hooks (PreToolUse, PostToolUse, Stop, ...),
written as Python inside the harness instead of shell commands in settings.
"""

from robomcp.agent.plugins.base import Plugin

__all__ = ["Plugin"]
