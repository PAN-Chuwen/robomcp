"""Agent version configs are validated by the harness's own rules, the `memory` lessons included."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from robomcp_platform.api.schemas import AgentVersionCreate
from robomcp_platform.hashing import content_hash


def test_agent_version_accepts_a_lesson_bank_and_hashes_it():
    a = AgentVersionCreate(name="verify+lessons", config={"mode": "verify", "memory": {"lessons": ["当甲时做乙"]}})
    b = AgentVersionCreate(name="verify+lessons", config={"mode": "verify", "memory": {"lessons": ["当丙时做丁"]}})
    assert content_hash(a.config) != content_hash(b.config)  # another bank is another version


@pytest.mark.parametrize("memory", [{"lessons": "当甲时做乙"}, {"lessons": ["x" * 301]},
                                    {"lessons": [f"lesson {i}" for i in range(13)]}, {"notes": []}])
def test_agent_version_rejects_a_bad_lesson_bank(memory):
    with pytest.raises(ValidationError):
        AgentVersionCreate(name="v", config={"mode": "verify", "memory": memory})
