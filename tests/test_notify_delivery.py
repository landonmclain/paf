"""Background completions reach the parent and the UI, whatever the turn is doing."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic_ai.exceptions import UserError

import paf.runtime as runtime
from paf.background_processes._events import (
    ProcessEvent,
    ProcessEventType,
    get_agent_emitter,
)
from ui import sse


def _bare_session(monkeypatch: pytest.MonkeyPatch, prompts: list[str]) -> Any:
    """A Session whose turns run a fake stream that records each prompt."""
    monkeypatch.setattr(runtime.Session, "__init__", lambda self, *a, **k: None)
    s = runtime.Session("x")
    s._run = None
    s._turn = None
    s._deferred_notifies = []
    s._notify_tasks = set()
    # One gate per turn: turn N runs until gates[N] is set.
    s.gates = [asyncio.Event() for _ in range(3)]

    async def stream(prompt: str, **_: object):
        prompts.append(prompt)
        await s.gates[len(prompts) - 1].wait()
        return
        yield  # an async generator that yields nothing

    s.stream = stream
    return s


def test_live_notify_publishes_message_to_turn_subscribers(monkeypatch):
    class LiveRun:
        def enqueue(self, content, priority="asap"):
            assert content == "[system] child done"
            return "enqueue-1"

    async def scenario():
        s = _bare_session(monkeypatch, [])
        turn = s.start_turn("question")
        await asyncio.sleep(0)
        s._run = LiveRun()
        events = turn.subscribe()
        next_event = asyncio.create_task(anext(events))
        await asyncio.sleep(0)
        assert s.notify("[system] child done") == "enqueue-1"
        event = await asyncio.wait_for(next_event, timeout=1)
        assert sse._serialize_turn(event) == (
            "background_message",
            {"id": "enqueue-1", "text": "[system] child done"},
        )
        await events.aclose()
        s._run = None
        s.gates[0].set()
        await turn._task

    asyncio.run(scenario())


def test_notify_while_a_turn_settles_becomes_the_next_turn(monkeypatch):
    prompts: list[str] = []
    started: list[str] = []

    async def scenario():
        s = _bare_session(monkeypatch, prompts)
        first = s.start_turn("user question")
        await asyncio.sleep(0)
        assert s._run is None and s.current_turn is first  # settling: no live run

        async def on_started():
            started.append("signal")

        assert s.notify("[system] child done", on_started=on_started) is None
        assert prompts == ["user question"]  # not dropped into the running turn
        s.gates[0].set()
        await first._task
        second = s.current_turn
        assert second is not None and second is not first
        assert second.origin == "notify"
        s.gates[1].set()
        await second._task
        await asyncio.gather(*s._notify_tasks)

    asyncio.run(scenario())
    assert prompts == ["user question", "[system] child done"]
    assert started == ["signal"]


def test_two_deferred_notifies_share_one_turn(monkeypatch):
    prompts: list[str] = []

    async def scenario():
        s = _bare_session(monkeypatch, prompts)
        first = s.start_turn("user question")
        await asyncio.sleep(0)
        s.notify("[system] a done")
        s.notify("[system] b done")
        s.gates[0].set()
        await first._task
        s.gates[1].set()
        await s.current_turn._task

    asyncio.run(scenario())
    assert prompts == ["user question", "[system] a done\n\n[system] b done"]


def test_notify_after_the_run_ended_is_deferred_not_lost(monkeypatch):
    prompts: list[str] = []

    class EndedRun:
        def enqueue(self, content, priority="asap"):
            raise UserError(
                "`enqueue` is not available because the agent run has ended."
            )

    async def scenario():
        s = _bare_session(monkeypatch, prompts)
        first = s.start_turn("user question")
        await asyncio.sleep(0)
        s._run = EndedRun()
        assert s.notify("[system] child done") is None
        s._run = None
        s.gates[0].set()
        await first._task
        s.gates[1].set()
        await s.current_turn._task

    asyncio.run(scenario())
    assert prompts == ["user question", "[system] child done"]


def test_aborted_turn_does_not_start_deferred_notifies(monkeypatch):
    prompts: list[str] = []

    async def scenario():
        s = _bare_session(monkeypatch, prompts)
        first = s.start_turn("user question")
        await asyncio.sleep(0)
        s.notify("[system] child done")
        first.cancel()  # shutdown / idle reaper
        await first._task
        assert first.outcome == "aborted"
        await asyncio.sleep(0)
        return s

    s = asyncio.run(scenario())
    assert s.current_turn is None
    assert prompts == ["user question"]


def test_notify_on_an_idle_lane_starts_a_turn_and_signals(monkeypatch):
    prompts: list[str] = []
    started: list[str] = []

    async def scenario():
        s = _bare_session(monkeypatch, prompts)
        s.gates[0].set()

        async def on_started():
            started.append("signal")

        assert s.notify("[system] child done", on_started=on_started) is None
        await s.current_turn._task
        await asyncio.gather(*s._notify_tasks)

    asyncio.run(scenario())
    assert prompts == ["[system] child done"]
    assert started == ["signal"]


class _Coordinator:
    agent_name = "notify-feed-agent"
    lane = "conversation"

    def task_history(self, conversation_id):
        return []


class _Connected:
    async def is_disconnected(self) -> bool:
        return False


def _first_frame(feed, timeout: float = 2.0) -> str:
    async def take():
        try:
            return await asyncio.wait_for(feed.__anext__(), timeout)
        finally:
            await feed.aclose()

    return asyncio.run(take())


def test_feed_replays_a_running_turn_on_connect(monkeypatch):
    monkeypatch.setattr(sse, "task_frames", lambda agent, scope: [])
    feed = sse._process_feed(
        _Coordinator(), "conv-1", _Connected(), has_turn=lambda: True
    )
    assert _first_frame(feed).startswith("event: turn\n")


def test_feed_sends_no_turn_frame_when_idle(monkeypatch):
    monkeypatch.setattr(sse, "task_frames", lambda agent, scope: [])
    monkeypatch.setattr(sse, "PROCESS_FEED_KEEPALIVE_SECONDS", 0.05)
    feed = sse._process_feed(
        _Coordinator(), "conv-1", _Connected(), has_turn=lambda: False
    )
    assert _first_frame(feed) == ": keepalive\n\n"


def test_feed_keepalive_does_not_drop_later_frames(monkeypatch):
    monkeypatch.setattr(sse, "task_frames", lambda agent, scope: [])
    monkeypatch.setattr(sse, "PROCESS_FEED_KEEPALIVE_SECONDS", 0.05)
    emitter = get_agent_emitter(_Coordinator.agent_name)

    async def scenario():
        feed = sse._process_feed(_Coordinator(), "conv-1", _Connected())
        frames = [await asyncio.wait_for(feed.__anext__(), 2)]  # keepalive
        await emitter.emit_process(
            ProcessEvent(
                id="r1",
                label="",
                status=ProcessEventType.turn_started,
                lane="conversation",
                scope="conv-1",
            )
        )
        while not frames[-1].startswith("event: turn"):
            frames.append(await asyncio.wait_for(feed.__anext__(), 2))
        await feed.aclose()
        return frames

    frames = asyncio.run(scenario())
    assert frames[0] == ": keepalive\n\n"
    assert frames[-1].startswith("event: turn\n")
