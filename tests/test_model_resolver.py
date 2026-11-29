"""Every agent paf builds from a spec model gets the same bounded client.

``resolve_model`` turns ``openrouter:`` / ``ollama:`` strings into paf's
bounded-timeout, no-retry models. These tests pin the resolver and that the
main agent's peers (subagent leaves, background agents, vision) go through it.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel

import paf.providers
from paf.providers import resolve_model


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
