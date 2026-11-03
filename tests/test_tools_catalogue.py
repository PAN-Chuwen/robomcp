"""The tool catalogue (robomcp.server.tools) and what the MCP server actually serves must agree: one tool, one set of facts."""

from __future__ import annotations

import asyncio
import inspect

from mcp.client import Client

import robomcp.server.app as server
from robomcp.robot import primitives, safety
from robomcp.server.tools import CATALOGUE, MOTION_TOOLS, TOOLS


def _served() -> dict[str, dict]:
    async def go():
        async with Client(server.server, mode="legacy") as client:
            return (await client.list_tools()).tools

    return {t.name: t.input_schema for t in asyncio.run(go())}


def test_the_server_serves_exactly_the_catalogued_tools():
    assert set(_served()) == set(TOOLS)
    assert len(CATALOGUE) == len(TOOLS)  # no tool listed twice


def test_each_motion_tool_takes_its_primitive_arguments_and_names_a_primitive():
    served = _served()
    for name in MOTION_TOOLS:
        t = TOOLS[name]
        assert t.primitive in primitives.PRIMITIVES, name
        assert set(served[name]["properties"]) == {*t.args, *t.optional, "arm"}, name
        # the primitive takes the tool's arguments positionally after (sim, arm), and the optional ones by keyword
        sig = inspect.signature(primitives.PRIMITIVES[t.primitive])
        sig.bind(None, None, *t.args, **{k: None for k in t.optional})


def test_arm_flag_matches_the_served_schemas():
    for name, schema in _served().items():
        assert ("arm" in schema.get("properties", {})) == TOOLS[name].arm, name


def test_the_safety_gate_checks_motion_tools_that_carry_free_coordinates():
    # the gate's own rule (robot side); every tool it checks must be a motion tool the server serves
    assert safety.GATED_TOOLS == {"move_to", "place_at", "pull"}
    assert safety.GATED_TOOLS <= set(MOTION_TOOLS)
