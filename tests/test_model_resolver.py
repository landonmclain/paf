"""Every agent paf builds from a spec model gets the same bounded client.

``resolve_model`` turns ``openrouter:`` / ``ollama:`` / ``local…:`` strings into
paf's bounded-timeout, no-retry models. These tests pin the resolver, the local
endpoints and their shared limiter, and that the main agent's peers (subagent
leaves, background agents, vision) go through it.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel

import paf.providers
from paf.providers import LocalEndpointError, resolve_model


def _echo(messages, info: AgentInfo):  # pragma: no cover - never called
    raise AssertionError("not called")


@pytest.mark.parametrize("model", ["openai:gpt-6-luna", "test", "anthropic:x", None])
def test_strings_without_a_paf_provider_pass_through(model):
    assert resolve_model(model) is model


def test_model_instances_pass_through():
    fn = FunctionModel(_echo)
    assert resolve_model(fn) is fn


@pytest.mark.parametrize("model", ["ollama:", "openrouter:"])
def test_a_prefix_without_a_model_name_passes_through(model):
    assert resolve_model(model) == model


def test_ollama_tag_keeps_its_colons():
    model = resolve_model("ollama:qwen3.8:27b-90k")
    assert isinstance(model, OllamaModel)
    assert model.model_name == "qwen3.8:27b-90k"


def test_openrouter_with_a_key_gets_the_bounded_client(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    model = resolve_model("openrouter:deepseek/deepseek-v4-flash-0731")
    assert isinstance(model, OpenRouterModel)
    assert model.model_name == "deepseek/deepseek-v4-flash-0731"
    assert model.client.max_retries == 0


def test_openrouter_without_a_key_stays_a_string(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert resolve_model("openrouter:a/b") == "openrouter:a/b"


# -- call sites -------------------------------------------------------------------


class _Recorder:
    """Stands in for ``resolve_model``: records the spec string, returns a TestModel."""

    def __init__(self) -> None:
        self.seen: list[Any] = []
        self.model = TestModel()

    def __call__(self, model):
        self.seen.append(model)
        return self.model


def test_subagent_leaf_gets_the_bounded_client(tmp_path):
    from paf.capabilities.subagents import load_leaf

    spec = {"name": "leaf", "model": "ollama:x", "instructions": "test"}
    (tmp_path / "leaf.yaml").write_text(yaml.safe_dump(spec))
    leaf = load_leaf(
        "leaf",
        store=None,
        filesystem_config={"root_dir": str(tmp_path)},
        spec_directory=tmp_path,
    )
    # pydantic-ai's stock provider also builds an OllamaModel from the string;
    # only paf's client has no retries and the 120s read timeout.
    model = leaf.agent.model
    assert isinstance(model, OllamaModel)
    assert model.model_name == "x"
    assert model.client.max_retries == 0
    assert model.client.timeout.read == 120.0


def test_memory_owner_resolves_its_spec_model(monkeypatch):
    from paf.capabilities.memory import _consolidate

    rec = _Recorder()
    built: dict[str, Any] = {}
    monkeypatch.setattr(_consolidate, "resolve_model", rec)
    monkeypatch.setattr(
        _consolidate, "_owner_spec_config", lambda: ("ollama:owner", {}, "guide")
    )
    monkeypatch.setattr(_consolidate, "_build_owner_memory", lambda *a, **k: object())
    monkeypatch.setattr(
        _consolidate, "Agent", lambda model, **kw: built.setdefault("model", model)
    )
    _consolidate._build_owner(None, agent_name="a", namespace="n")
    assert rec.seen == ["ollama:owner"]
    assert built["model"] is rec.model


def test_pair_reviewer_resolves_its_spec_model(monkeypatch):
    from paf.capabilities.memory import _pairwise

    rec = _Recorder()
    monkeypatch.setattr(paf.providers, "resolve_model", rec)
    monkeypatch.setattr(
        _pairwise, "_judge_spec", lambda: ("ollama:judge", None, "", "")
    )
    agent = _pairwise._agent(str, "judge")
    assert rec.seen == ["ollama:judge"]
    assert agent.model is rec.model


def test_thread_summarizer_resolves_its_spec_model(monkeypatch):
    import paf.degeneration_guard
    from paf.capabilities.thread_summarizer import _summarize

    rec = _Recorder()
    ran: dict[str, Any] = {}

    async def fake_run(agent, prompt):
        ran["model"] = agent.model
        return SimpleNamespace(output="beats")

    monkeypatch.setattr(paf.providers, "resolve_model", rec)
    monkeypatch.setattr(paf.degeneration_guard, "run_guarded", fake_run)
    monkeypatch.setattr(
        _summarize, "_summarizer_spec_config", lambda: ("ollama:summ", {}, 1)
    )
    monkeypatch.setattr(
        _summarize, "SummarizerPrompt", lambda span, cid: SimpleNamespace(render=str)
    )
    assert asyncio.run(_summarize.summarize_span([], None)) == "beats"
    assert rec.seen == ["ollama:summ"]
    assert ran["model"] is rec.model


def test_keyword_curator_resolves_its_spec_model(monkeypatch):
    from paf.capabilities.keyword_curator import _curate

    rec = _Recorder()
    monkeypatch.setattr(paf.providers, "resolve_model", rec)
    monkeypatch.setattr(_curate, "_spec_config", lambda: ("ollama:cur", {}, 1))
    agent = _curate.build_agent(["r1"])
    assert rec.seen == ["ollama:cur"]
    assert agent.model is rec.model


def test_keyword_curator_override_skips_the_resolver(monkeypatch):
    from paf.capabilities.keyword_curator import _curate

    rec = _Recorder()
    fn = FunctionModel(_echo)
    monkeypatch.setattr(paf.providers, "resolve_model", rec)
    monkeypatch.setattr(_curate, "_spec_config", lambda: ("ollama:cur", {}, 1))
    assert _curate.build_agent(["r1"], model=fn).model is fn
    assert rec.seen == []


def test_vision_resolves_its_model(monkeypatch):
    from paf.capabilities.visual import _vision

    rec = _Recorder()
    ran: dict[str, Any] = {}

    async def fake_run(agent, content):
        ran["model"] = agent.model
        return SimpleNamespace(output="a cat")

    monkeypatch.setattr(paf.providers, "resolve_model", rec)
    monkeypatch.setattr(_vision, "run_guarded", fake_run)
    out = asyncio.run(_vision._run_vision("ollama:vis", [b"png"], "describe"))
    assert out == "a cat"
    assert rec.seen == ["ollama:vis"]
    assert ran["model"] is rec.model


# -- local endpoints -----------------------------------------------------------------


@pytest.fixture
def local_env(monkeypatch):
    """No ``LOCAL_*`` settings from the shell, and a fresh limiter cache."""
    from paf.providers import local

    for var in list(os.environ):
        if var.startswith("LOCAL_"):
            monkeypatch.delenv(var)
    monkeypatch.setattr(local, "_LIMITERS", {})
    return monkeypatch


def _base_url(model) -> str:
    return str(model.client.base_url).rstrip("/")


def _write_leaf(directory, name: str, model: str) -> None:
    spec = {"name": name, "model": model, "instructions": "test"}
    (directory / f"{name}.yaml").write_text(yaml.safe_dump(spec))


def _load(directory, name: str):
    from paf.capabilities.subagents import load_leaf

    return load_leaf(
        name,
        store=None,
        filesystem_config={"root_dir": str(directory)},
        spec_directory=directory,
    )


def test_local_default_endpoint(local_env):
    model = resolve_model("local:foo:bar")
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "foo:bar"
    assert _base_url(model) == "http://127.0.0.1:8080/v1"
    assert model.client.max_retries == 0
    assert model.client.timeout.read == 120.0


def test_local_default_endpoint_follows_its_base_url(local_env):
    local_env.setenv("LOCAL_BASE_URL", "http://10.0.0.5:9000/v1")
    assert _base_url(resolve_model("local:foo")) == "http://10.0.0.5:9000/v1"


def test_named_endpoint_requires_its_base_url(local_env):
    with pytest.raises(LocalEndpointError, match="LOCAL_CODER_BASE_URL"):
        resolve_model("local-coder:inkling")


def test_named_endpoint_reads_its_settings(local_env):
    local_env.setenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:9999/v1")
    local_env.setenv("LOCAL_CODER_TIMEOUT", "300")
    local_env.setenv("LOCAL_CODER_API_KEY", "secret")
    local_env.setenv("LOCAL_BASE_URL", "http://default:1/v1")  # not used
    model = resolve_model("local-coder:inkling")
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "inkling"
    assert _base_url(model) == "http://127.0.0.1:9999/v1"
    assert model.client.timeout.read == 300.0
    assert model.client.timeout.connect == 5.0
    assert model.client.api_key == "secret"


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("LOCAL_CODER_TIMEOUT", "0"),
        ("LOCAL_CODER_TIMEOUT", "-1"),
        ("LOCAL_CODER_TIMEOUT", "abc"),
        ("LOCAL_CODER_MAX_CONCURRENCY", "0"),
        ("LOCAL_CODER_MAX_CONCURRENCY", "x"),
    ],
)
def test_bad_endpoint_settings_raise(local_env, var, value):
    local_env.setenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:9999/v1")
    local_env.setenv(var, value)
    with pytest.raises(LocalEndpointError, match=var):
        resolve_model("local-coder:x")


@pytest.mark.parametrize(
    "model", ["local-:x", "local-Coder:x", "local-a_b:x", "local:"]
)
def test_malformed_local_strings_raise(local_env, model):
    with pytest.raises(LocalEndpointError):
        resolve_model(model)


def test_localhost_is_not_a_local_endpoint(local_env):
    assert resolve_model("localhost:x") == "localhost:x"


def _limited(local_env) -> ConcurrencyLimitedModel:
    local_env.setenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:9999/v1")
    local_env.setenv("LOCAL_CODER_MAX_CONCURRENCY", "1")
    model = resolve_model("local-coder:x")
    assert isinstance(model, ConcurrencyLimitedModel)
    return model


def test_max_concurrency_wraps_with_one_shared_limiter(local_env):
    first = _limited(local_env)
    second = resolve_model("local-coder:y")
    assert isinstance(second, ConcurrencyLimitedModel)
    assert first._limiter is second._limiter
    assert first.wrapped is not second.wrapped  # clients are not shared


def test_without_max_concurrency_the_model_is_not_wrapped(local_env):
    local_env.setenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:9999/v1")
    assert isinstance(resolve_model("local-coder:x"), OpenAIChatModel)


def test_subagent_leaf_on_a_named_endpoint(local_env, tmp_path):
    local_env.setenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:9999/v1")
    _write_leaf(tmp_path, "leaf", "local-coder:x")
    model = _load(tmp_path, "leaf").agent.model
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "x"
    assert _base_url(model) == "http://127.0.0.1:9999/v1"
    assert model.client.max_retries == 0


def test_subagent_leaves_share_the_parents_endpoint_limiter(local_env, tmp_path):
    parent = _limited(local_env)
    _write_leaf(tmp_path, "leaf_a", "local-coder:a")
    _write_leaf(tmp_path, "leaf_b", "local-coder:b")
    leaf_models = [_load(tmp_path, n).agent.model for n in ("leaf_a", "leaf_b")]
    for model in leaf_models:
        assert isinstance(model, ConcurrencyLimitedModel)
        assert model._limiter is parent._limiter


def test_subagent_leaf_without_its_endpoint_fails_at_load(local_env, tmp_path):
    _write_leaf(tmp_path, "leaf", "local-coder:x")
    with pytest.raises(LocalEndpointError, match="LOCAL_CODER_BASE_URL"):
        _load(tmp_path, "leaf")


def test_local_thinking_is_sent_in_the_reasoning_content_field(local_env):
    from tests.test_ollama_provider import _assistant_message

    model = resolve_model("local:any")
    assert isinstance(model, OpenAIChatModel)
    messages = [
        ModelRequest(parts=[UserPromptPart(content="go")]),
        ModelResponse(
            parts=[
                ThinkingPart(
                    content="step by step",
                    id="reasoning_content",
                    provider_name=model.system,
                ),
                TextPart(content="Reading the file."),
            ]
        ),
    ]
    msg = _assistant_message(model, messages)
    assert msg["reasoning_content"] == "step by step"
    assert "<think>" not in (msg.get("content") or "")


class _InFlight:
    """A streaming FunctionModel that records how many streams overlap."""

    def __init__(self) -> None:
        self.now = 0
        self.peak = 0

    async def stream(self, messages, info: AgentInfo) -> AsyncIterator[str]:
        self.now += 1
        self.peak = max(self.peak, self.now)
        try:
            for chunk in ("a", "b", "c"):
                await asyncio.sleep(0.02)
                yield chunk
        finally:
            self.now -= 1


async def _stream_all(model, count: int) -> list[str]:
    async def one() -> str:
        async with Agent(model).run_stream("go") as result:
            return await result.get_output()

    return await asyncio.gather(*(one() for _ in range(count)))


def test_endpoint_limiter_holds_through_a_stream(local_env):
    probe = _InFlight()
    model = ConcurrencyLimitedModel(
        FunctionModel(stream_function=probe.stream),
        limiter=_limited(local_env)._limiter,
    )
    assert asyncio.run(_stream_all(model, 2)) == ["abc", "abc"]
    assert probe.peak == 1


def test_endpoint_limiter_works_across_event_loops(local_env):
    # The limiter is cached per process, but each asyncio.run is a new loop
    # (the CLI and tests make several). A waiter in a second loop must not trip
    # over a semaphore bound to the first.
    probe = _InFlight()
    model = ConcurrencyLimitedModel(
        FunctionModel(stream_function=probe.stream),
        limiter=_limited(local_env)._limiter,
    )
    assert asyncio.run(_stream_all(model, 1)) == ["abc"]
    assert asyncio.run(_stream_all(model, 2)) == ["abc", "abc"]
    assert asyncio.run(_stream_all(model, 3)) == ["abc"] * 3
    assert probe.peak == 1


def _live_model_id(base_url: str) -> str | None:
    import httpx

    try:
        response = httpx.get(f"{base_url.rstrip('/')}/models", timeout=2.0)
        response.raise_for_status()
        return response.json()["data"][0]["id"]
    except Exception:  # noqa: BLE001 - any failure means "not running"
        return None


@pytest.mark.live
def test_live_local_coder_endpoint_runs_a_tool():
    base_url = os.environ.get("LOCAL_CODER_BASE_URL")
    model_id = _live_model_id(base_url) if base_url else None
    if model_id is None:
        pytest.skip("LOCAL_CODER_BASE_URL is unset or not answering /v1/models")

    agent = Agent(resolve_model(f"local-coder:{model_id}"))

    @agent.tool_plain
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    async def go():
        async with agent.run_stream("Use the add tool to compute 2+3.") as result:
            output = await result.get_output()
            return output, result.all_messages()

    output, messages = asyncio.run(go())
    calls = [
        part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert "5" in output
    assert [call.tool_name for call in calls] == ["add"]
