"""Provider-specific model construction and defaults.

Each module owns the model construction and defaults for one model provider
(OpenRouter, OpenAI, Anthropic, ...). :func:`resolve_model` dispatches here
based on the model string prefix; provider-specific concerns never leak into
``paf.specs``.
"""

from paf.providers.local import LocalEndpointError
from paf.providers.openrouter import model_with_client
from paf.providers.resolve import resolve_model

__all__ = ["LocalEndpointError", "model_with_client", "resolve_model"]
