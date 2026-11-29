"""Model profiles shared by the local OpenAI-compatible providers."""

from __future__ import annotations

from pydantic_ai.profiles.openai import OpenAIModelProfile

# Past thinking goes back to the server in the assistant message's
# ``reasoning_content`` field, not as inline ``<think>`` text. A server that drops
# historical ``reasoning_content`` (Strata does by default) then keeps old
# reasoning out of the prompt; sent inline, it is replayed on every step (about
# 73% of one long agent turn's tokens) and compaction cannot trim it.
THINKING_PROFILE = OpenAIModelProfile(
    openai_chat_send_back_thinking_parts="field",
    openai_chat_thinking_field="reasoning_content",
)
