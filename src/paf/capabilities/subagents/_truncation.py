"""Reject incomplete model responses before subagent tools can execute."""

from typing import Any

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import ModelRequestContext


class RejectTruncatedResponse(AbstractCapability[Any]):
    """Retry length-limited responses instead of accepting partial output."""

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        if response.finish_reason == "length":
            raise ModelRetry(
                "The response was cut off by the output token limit and was not "
                "executed or accepted. Retry with smaller, complete tool calls; "
                "split large file writes into shorter operations."
            )
        return response
