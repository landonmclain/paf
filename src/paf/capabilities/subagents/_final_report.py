"""Reserve the final allowed model request for a subagent handoff."""

from dataclasses import replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestContext


class FinalReportAtLimit(AbstractCapability[Any]):
    """Remove tools and request an honest handoff on the last model request."""

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        limit = ctx.usage_limits.request_limit if ctx.usage_limits else None
        if limit is None or ctx.usage.requests < limit - 1:
            return request_context
        prompt = (
            "You have reached the final model request for this task. No more tool "
            "calls are available. Produce your final response now. Report what you "
            "changed, tests actually run and their results, incomplete work, and "
            "any errors or blockers. Do not claim unfinished work is complete."
        )
        return replace(
            request_context,
            messages=[
                *request_context.messages,
                ModelRequest(parts=[UserPromptPart(prompt)]),
            ],
            model_request_parameters=replace(
                request_context.model_request_parameters,
                function_tools=[],
                native_tools=[],
            ),
        )
