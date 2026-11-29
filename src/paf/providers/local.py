"""Local OpenAI-compatible endpoints: ``local:<model>`` and ``local-<name>:<model>``.

``local:`` targets the default endpoint; ``local-<name>:`` a named one, so a
deployment can run several local servers (llama-server, NInfer, vLLM, ...) and
point each spec, subagent leaf included, at one of them. Every endpoint is
configured from the environment when the model is resolved:

- ``LOCAL_[<NAME>_]BASE_URL``: the server's ``/v1`` URL. The default endpoint
  falls back to llama-server's own default port; a named endpoint must set it.
- ``LOCAL_[<NAME>_]API_KEY``: placeholder key, default ``local``.
- ``LOCAL_[<NAME>_]TIMEOUT``: read timeout in seconds, default 120.
- ``LOCAL_[<NAME>_]MAX_CONCURRENCY``: at most this many requests in flight to
  the endpoint across the whole process (parent, background children and
  background agents share one limiter). Unset means no limit in paf.

Why limit here when the server already queues: the client's read timeout runs
while a request waits in the server's queue, so behind a long step on a
one-slot server a second request would time out. Waiting on paf's limiter
happens before the request is sent, so the read timeout only measures the
server's own work.

Like the other providers, the client is bounded (``max_retries=0``) so a stall
surfaces as a ``ModelAPIError`` instead of a long freeze. Clients are not
cached: an ``httpx`` client must not outlive the event loop it was first used on.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from openai import AsyncOpenAI
from openai import Timeout as OpenAITimeout
from pydantic_ai import ConcurrencyLimiter
from pydantic_ai.models import Model
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from paf.providers._profiles import THINKING_PROFILE

LOCAL_PREFIX = re.compile(r"^local(?:-(?P<name>[a-z][a-z0-9]*))?:(?P<model>.+)$")
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
LOCAL_CLIENT_TIMEOUT_S = 120.0
LOCAL_CLIENT_CONNECT_S = 5.0

# One limiter per endpoint per process, keyed by endpoint name ("" = default).
# A limiter is reusable across event loops, contended or not
# (tests/test_model_resolver.py pins this), so no per-loop key is needed.
_LIMITERS: dict[str, ConcurrencyLimiter] = {}


class LocalEndpointError(ValueError):
    """A ``local…`` model string or its endpoint configuration is invalid."""


@dataclass(frozen=True)
class LocalEndpoint:
    """One local endpoint's settings, read from the environment."""

    name: str | None  # None = the default endpoint
    base_url: str
    api_key: str
    read_timeout: float
    max_concurrency: int | None


def is_local_model(model: str) -> bool:
    """True for ``local:`` / ``local-`` strings, valid or not (``localhost:x`` is not)."""
    return model.startswith(("local:", "local-"))


def parse_local_model(model: str) -> tuple[str | None, str]:
    """Split a ``local…`` string into (endpoint name, model name), or raise."""
    match = LOCAL_PREFIX.match(model)
    if match is None:
        raise LocalEndpointError(
            f"{model!r}: use local:<model> or local-<name>:<model>, "
            "with <name> lowercase letters and digits starting with a letter"
        )
    return match["name"], match["model"]


def _env_prefix(name: str | None) -> str:
    return f"LOCAL_{name.upper()}_" if name else "LOCAL_"


def endpoint_config(name: str | None) -> LocalEndpoint:
    """Read an endpoint's settings from the environment; raise on a bad value."""
    prefix = _env_prefix(name)
    label = f"local-{name}" if name else "local"
    base_url = os.environ.get(f"{prefix}BASE_URL") or (
        None if name else DEFAULT_LOCAL_BASE_URL
    )
    if base_url is None:
        raise LocalEndpointError(
            f"{label}: set {prefix}BASE_URL to the server's /v1 URL"
        )

    timeout_raw = os.environ.get(f"{prefix}TIMEOUT")
    read_timeout = LOCAL_CLIENT_TIMEOUT_S
    if timeout_raw is not None:
        try:
            read_timeout = float(timeout_raw)
        except ValueError:
            read_timeout = 0.0
        if not read_timeout > 0:
            raise LocalEndpointError(f"{prefix}TIMEOUT must be a positive number")

    concurrency_raw = os.environ.get(f"{prefix}MAX_CONCURRENCY")
    max_concurrency: int | None = None
    if concurrency_raw is not None:
        try:
            max_concurrency = int(concurrency_raw)
        except ValueError:
            max_concurrency = 0
        if max_concurrency < 1:
            raise LocalEndpointError(
                f"{prefix}MAX_CONCURRENCY must be a positive integer"
            )

    return LocalEndpoint(
        name=name,
        base_url=base_url,
        api_key=os.environ.get(f"{prefix}API_KEY") or "local",
        read_timeout=read_timeout,
        max_concurrency=max_concurrency,
    )


def _limiter(endpoint: LocalEndpoint, max_running: int) -> ConcurrencyLimiter:
    """The endpoint's process-wide limiter; the first resolution's size wins."""
    key = endpoint.name or ""
    limiter = _LIMITERS.get(key)
    if limiter is None:
        limiter = ConcurrencyLimiter(
            max_running=max_running, name=f"local-{endpoint.name or 'default'}"
        )
        _LIMITERS[key] = limiter
    return limiter


def model_with_client(model_name: str, endpoint: LocalEndpoint) -> Model:
    """Build an ``OpenAIChatModel`` on a bounded, no-retry client for ``endpoint``.

    ``model_name`` is passed to the server as-is. When the endpoint sets
    ``MAX_CONCURRENCY`` the model is wrapped in a ``ConcurrencyLimitedModel``
    holding the endpoint's shared limiter for the whole request, stream included.
    """
    client = AsyncOpenAI(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        timeout=OpenAITimeout(endpoint.read_timeout, connect=LOCAL_CLIENT_CONNECT_S),
        max_retries=0,
    )
    model: Model = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(openai_client=client),
        profile=THINKING_PROFILE,
    )
    if endpoint.max_concurrency is not None:
        model = ConcurrencyLimitedModel(
            model, limiter=_limiter(endpoint, endpoint.max_concurrency)
        )
    return model
