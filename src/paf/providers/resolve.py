"""Turn a spec's model string into paf's bounded-client model.

Every place paf builds an ``Agent`` from a spec model goes through
:func:`resolve_model`: the main agent, subagent leaves, the background agents
(memory owner, pair reviewer, thread summarizer, keyword curator) and the
vision side-call. Without it only the main agent got the bounded clients; the
rest fell through to pydantic-ai's defaults (600s read timeout, SDK retries).
"""

from __future__ import annotations

from pydantic_ai.models import Model

from paf.providers.ollama import model_with_client as ollama_model_with_client
from paf.providers.openrouter import model_with_client as openrouter_model_with_client


def resolve_model(model: str | Model | None) -> str | Model | None:
    """Return paf's bounded-client model for ``model`` where paf has one.

    - ``openrouter:<slug>`` becomes an ``OpenRouterModel``, or stays the plain
      string when ``OPENROUTER_API_KEY`` is unset (its own missing-key error
      then applies).
    - ``ollama:<tag>`` becomes an ``OllamaModel`` on ``OLLAMA_BASE_URL``.
    - Anything else (``None``, a ``Model`` instance, ``openai:...``, ``test``)
      comes back unchanged.
    """
    if not isinstance(model, str):
        return model
    provider, _, name = model.partition(":")
    if not name:
        return model
    if provider == "openrouter":
        return openrouter_model_with_client(name) or model
    if provider == "ollama":
        return ollama_model_with_client(name)
    return model
