"""Retry defaults and safe, useful error details for spec-built agents."""

import pytest
from pydantic_ai import AgentSpec
from pydantic_ai.exceptions import UnexpectedModelBehavior

from paf.capabilities.profiles import AgentProfile
from paf.errors import model_error_detail
from paf.specs import AgentBuildSnapshot, build_agent


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, (3, 3)), (5, (5, 5)), ({"output": 4}, (3, 4)), (0, (0, 0))],
)
def test_main_agent_spec_retry_defaults(configured, expected):
    spec = AgentSpec(model="test", retries=configured)
    snapshot = AgentBuildSnapshot(
        spec=spec, profile=AgentProfile(name="empty", capability_names=())
    )
    agent = build_agent("test", snapshot=snapshot)
    assert (agent._max_tool_retries, agent._max_output_retries) == expected


def test_partial_main_agent_override_keeps_other_default():
    snapshot = AgentBuildSnapshot(
        spec=AgentSpec(model="test"),
        profile=AgentProfile(name="empty", capability_names=()),
    )
    agent = build_agent("test", snapshot=snapshot, retries={"tools": 4})
    assert (agent._max_tool_retries, agent._max_output_retries) == (4, 3)


def test_model_error_detail_keeps_bounded_cause():
    cause = ValueError("invalid output " + "x" * 1000)
    error = UnexpectedModelBehavior("Exceeded maximum output retries (3)")
    error.__cause__ = cause
    detail = model_error_detail(error)
    assert detail.startswith(
        "Exceeded maximum output retries (3); cause: invalid output"
    )
    assert len(detail) < 550


def test_unrelated_exception_cause_is_not_exposed():
    error = RuntimeError("request failed")
    error.__cause__ = ValueError("internal detail")
    assert model_error_detail(error) == "request failed"
