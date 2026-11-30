"""Retry budgets for agents built from PAF specs."""

from pydantic_ai import AgentSpec
from pydantic_ai.agent import AgentRetries

DEFAULT_AGENT_RETRIES = 3


def spec_retry_defaults(spec: AgentSpec) -> AgentRetries:
    """Fill omitted budgets without overriding a spec's explicit choices."""
    configured = spec.retries
    if isinstance(configured, int):
        return {"tools": configured, "output": configured}
    return {
        "tools": DEFAULT_AGENT_RETRIES,
        "output": DEFAULT_AGENT_RETRIES,
        **(configured or {}),
    }
