"""paf SSE transport — thin HTTP stream over the ``Session`` runtime.

A minimal FastAPI surface that exposes the runtime's turn event stream + the
background-task timeline over standard SSE, with REST controls for
steer/cancel, so a decoupled web frontend (paf-ui, Next.js + AI Elements) can
consume paf without Gradio.

Design:
- One ``Session`` per conversation id, held in an in-memory registry. Each
  active conversation opens its OWN ``/api/chat`` SSE stream; steer/cancel are
  per-lane REST POSTs addressed to that lane's conversation id.
- The runtime owns resume/date-stamping/``{profile}:{cid}`` scoping — we pass
  the raw prompt + a plain conversation id and let ``Session.stream()`` do it.
- ``/api/chat`` emits turn events as ``event: <kind>`` frames ONLY. Background
  task frames are NOT merged into the turn stream — they ride the dedicated
  ``GET /api/processes/stream`` feed (turn-independent, no turn-end sentinel),
  so background maintenance can never interleave into (and tear) a thinking/
  text block.

Transport only — no runtime changes, no pydantic-ai imports beyond Session.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

# Message/part types for serializing restored conversation history
# (session.history is a list of pydantic-ai ModelMessage).
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from paf.approvals import ApprovalRequest, ApprovalRequested, ApprovalResolved
from paf.background_processes._events import (
    ProcessEvent,
    ProcessEventType,
    get_agent_emitter,
)
from paf.capabilities import PROFILES
from paf.capabilities.planning._events import PlanEventType
from paf.capabilities.planning._registry import get_plan_emitter
from paf.capabilities.visual import (
    MAX_UPLOAD_BYTES,
    Describer,
    UploadError,
    UploadMeta,
    UploadStore,
    is_upload_id,
    split_image_blocks,
)
from paf.clients import (
    UnknownImageError,
    notify_message,
    plan_snapshot,
    prompt_with_images,
    task_frames,
)
from paf.config import DATA_DIR
from paf.conversations import (
    ConversationMetaStore,
    ProjectExistsError,
    ProjectNotFoundError,
    ProjectStore,
    default_project_store,
    overlay_meta,
    persisted_lanes,
)
from paf.observability.instrumentation import root_span
from paf.project_roots import ProjectRootError, project_root
from paf.push import (
    AgentPusher,
    InvalidSubscription,
    PushService,
    default_push_service,
    settled_payload,
)
from paf.runtime import (
    BackgroundMessage,
    Session,
    StreamEvent,
    ToolError,
    ToolRunning,
    TurnSettled,
    TurnStreamEvent,
)
from paf.specs import spec_project_root_policy, spec_visual_config

if TYPE_CHECKING:
    from paf.capabilities._storage import FlatFileStorage

log = logging.getLogger(__name__)


def _enable_info_logs(*names: str) -> None:
    """Make INFO from these loggers reach the journal.

    uvicorn's ``--log-level`` configures only uvicorn's own loggers; the root
    logger has no handler, so application ``log.info`` lines (push decisions,
    idle-session closes) were silently dropped. Attach a stderr handler (systemd
    captures it) in uvicorn's ``INFO:     message`` style. Idempotent.
    """
    for name in names:
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        if not any(getattr(h, "_paf_info", False) for h in lg.handlers):
            h = logging.StreamHandler()
            h.setFormatter(
                logging.Formatter("%(levelname)s:     [%(name)s] %(message)s")
            )
            h._paf_info = True  # type: ignore[attr-defined]
            lg.addHandler(h)


_enable_info_logs(__name__, "paf.push")

# Default agent when the caller doesn't specify one — mirrors ui/web.py's
# "demo" profile convention so a bare /api/chat gives a working demo lane.
DEFAULT_AGENT = "demo_assistant"


def _profile_for(agent_name: str) -> Any | None:
    """Resolve the spec-declared profile for an agent, matching ui/web.py.

    demo_assistant -> DEMO_PROFILE ("demo"); everything else -> the spec's
    declared profile (or None, letting the Session fall back to its default).
    """
    from paf.specs import resolve_profile_name

    pname = resolve_profile_name(agent_name)
    if pname and pname in PROFILES:
        return PROFILES[pname]
    return PROFILES.get("demo") if agent_name == DEFAULT_AGENT else None


# ---------------------------------------------------------------------------
# Session registry: "{agent}:{conversation_id}" -> Session. One Session per lane.
# ---------------------------------------------------------------------------
_sessions: dict[str, Session] = {}
# Last ACTIVITY on a lane (create, chat turn, steer, notify): the lane's
# `updated_at` in the sidebar list. Reads (history, plan, tasks, process feeds,
# rejoin) must not bump it — a page load reading the default/active lane made
# that lane "newest" and the UI auto-selected it instead of the real latest.
_sessions_last_used: dict[str, float] = {}
# Last ACCESS of any kind (activity or read): the idle sweeper's keepalive.
_sessions_touched: dict[str, float] = {}

# The single scheduled-tasks run queue + scheduler, constructed in ``_lifespan``
# (started on boot, stopped on shutdown). Shared by every agent's capability so
# ``run_scheduled_task`` enqueues into the same queue the scheduler fires into.
_scheduled_tasks_queue: Any = None
_scheduled_tasks_scheduler: Any = None

# Set during lifespan teardown so turns aborted by shutdown don't push "stopped".
_shutting_down = False

# Idle TTL: a lane untouched for IDLE_TTL_SECONDS is closed and evicted
# (Session.close() flushes spans; a re-touch lazily recreates + resumes from the
# store via the same {agent}:{conversation_id}, so an idle lane is cheap, not lost).
IDLE_TTL_SECONDS = 30 * 60  # 30 min


def _session_key(agent: str, conversation_id: str) -> str:
    return f"{agent}:{conversation_id}"


def _now() -> float:
    # Wall clock, not monotonic: last-activity doubles as the lane's `updated_at`,
    # which is compared against persisted run start times (epoch) and shown in
    # the UI. The idle sweeper only needs differences, which this still gives.
    return time.time()


async def _get_session(
    conversation_id: str, agent: str, *, activity: bool = False
) -> Session:
    """Look up (or lazily create) a lane's Session and mark it touched.

    ``activity=True`` also bumps the lane's last-activity (its sidebar
    ``updated_at``); pass it only for writes that move the conversation along.
    """
    key = _session_key(agent, conversation_id)
    session = _sessions.get(key)
    if session is None:
        session = Session(
            agent,
            profile=_profile_for(agent),
            conversation_id=conversation_id,
            resume_window=300,
            on_complete=functools.partial(_notify_agent, agent),
            scheduled_tasks_queue=_scheduled_tasks_queue,
            on_turn_settled=functools.partial(_on_turn_settled, agent),
            push_notifier=_agent_pusher,
        )
        session.attach_background()
        _sessions[key] = session
    now = _now()
    _sessions_touched[key] = now
    if activity:
        _sessions_last_used[key] = now
    return session


async def _notify_agent(
    agent: str, run_id: str, conversation_id: str | None, ok: bool, detail: str
) -> None:
    """Deliver a background-process completion message to the originating lane.

    The shell queue fires this when a ``notify_on_completion`` process finishes,
    and the Subagents capability when a background delegation settles.
    The queue passes the already-scoped cid (``{profile}:{cid}``); we strip the
    profile prefix and look up (or create) the registry Session so the notify
    lands in the SAME session the UI's ``/api/chat``/history reads — making the
    completion visible live instead of only after a server restart. Delivery
    goes through ``Session.notify`` (the Phase-3 steer gate): the message is
    steered into a live AgentRun when one is running, else it becomes a new
    detached turn — never a raw ``stream()``, which would clobber a live turn's
    ``_token``/``_run``/``history``.
    """
    if conversation_id is None:
        return
    raw_cid = (
        conversation_id.split(":", 1)[1] if ":" in conversation_id else conversation_id
    )
    session = await _get_session(raw_cid, agent, activity=True)
    # A NEW trace, grouped with the conversation by session id. This runs in the
    # background worker, whose inherited current span is the turn that started
    # the job (often long finished) — nesting under it buried the notify turn
    # and everything it triggers (memory, summaries) inside that old trace. The
    # notify turn's task is created inside this span, so it nests here instead.
    with root_span(
        f"paf.notify.{run_id}",
        new_trace=True,
        **{"langfuse.session.id": conversation_id},
        agent=agent,
        conversation_id=conversation_id,
        run_id=run_id,
        ok=ok,
        detail=detail,
    ):
        # When the notify starts a new turn (now, or after a settling turn
        # clears) signal the conversation-lane process feed so the UI
        # re-attaches and streams the model response. A notify steered into a
        # live turn is already streaming to the UI, so it gets no signal.
        session.notify(
            notify_message(run_id, detail),
            on_started=functools.partial(
                _emit_turn_started, agent, conversation_id, run_id
            ),
        )


# Agent-chosen pushes (the `send_push` tool) share one rate-limit / dedupe state
# across all lanes. It resolves the push service lazily, so tests can swap
# `_push_service`.
_agent_pusher = AgentPusher(lambda: _push_service())


async def _on_turn_settled(agent: str, settled: TurnSettled) -> None:
    """Push a settled turn per the hybrid policy (``paf.push.settled_payload``).

    Runs in its own task (see ``TurnHandle._schedule_settled``), so a slow push
    service never delays the turn; failures are the caller's to log.
    """
    svc = _push_service()
    if not svc.enabled or (settled.outcome == "aborted" and _shutting_down):
        return
    title = "paf"
    if settled.conversation_id:
        title = _meta_store(agent).get(settled.conversation_id).get("title") or title
    payload = settled_payload(settled, title=title)
    if payload is None:
        log.info(
            "push skipped for %s:%s (origin=%s outcome=%s pushed=%s)",
            agent,
            settled.conversation_id,
            settled.origin,
            settled.outcome,
            settled.pushed,
        )
        return
    # Skip any device that is looking at this conversation right now (it sees the
    # result); only push to the others. Nothing is sent if that's every device.
    watching = svc.presence.watching(agent, settled.conversation_id)
    devices = svc.store.all()
    if devices and all(d["endpoint"] in watching for d in devices):
        log.info(
            "push skipped for %s:%s: every device is watching it",
            agent,
            settled.conversation_id,
        )
        return
    counts = await svc.broadcast(payload, exclude=watching, ttl=6 * 3600)
    log.info(
        "push %s:%s %s -> %s (watching, skipped: %d)",
        agent,
        settled.conversation_id,
        settled.outcome,
        counts,
        len(watching),
    )


async def _scheduled_run_turn(agent: str, cid: str, content: str, run_id: str) -> None:
    """Run a scheduled job's agent turn in its origin conversation.

    The scheduled-tasks queue's ``run_turn`` seam: get (or create) the lane's
    Session and deliver the content through ``Session.notify`` (the steer gate),
    exactly like a background-process completion notification. The job's
    ``conversation_id`` carries the ``{agent}:`` profile prefix (like the shell
    queue's cid), so strip it before the registry lookup — otherwise we build a
    new session keyed on the prefixed id instead of the real lane.

    When the notify starts a new turn, signal the conversation-lane process
    feed so the UI re-attaches and streams the model response live (mirrors
    ``_notify_agent``); a steered notify is already part of a streaming turn,
    so no signal is needed.
    """
    raw_cid = cid.split(":", 1)[1] if ":" in cid else cid
    session = await _get_session(raw_cid, agent, activity=True)
    session.notify(
        content, on_started=functools.partial(_emit_turn_started, agent, cid, run_id)
    )


async def _emit_turn_started(agent: str, conversation_id: str, run_id: str) -> None:
    """Signal the conversation-lane process feed that a notify turn started.

    Emits a ``turn_started`` ProcessEvent on the per-agent emitter so the
    matching conversation feed forwards it as a ``turn:`` frame. The UI uses
    that frame to re-attach to the detached notify turn (``rejoinTurn``) and
    stream its model response. Only called when the notify actually started a
    new turn (idle lane); a steered notify is already part of a streaming turn.
    """
    try:
        emitter = get_agent_emitter(agent)
        await emitter.emit_process(
            ProcessEvent(
                id=run_id,
                label="",
                status=ProcessEventType.turn_started,
                lane="conversation",
                scope=conversation_id,
            )
        )
    except Exception:  # noqa: BLE001 - a broken signal must never break the notify
        log.warning("turn-started emit failed", exc_info=True)


# ---------------------------------------------------------------------------
# Conversation meta + project registry stores
#
# User-owned stores (``paf.conversations``) behind the shared storage seam,
# kept OUT of ``data/memory/`` — conversation titles/projects are a
# UI/conversation concern, not agent memory. Conversation meta is per agent:
# ``<project_root>/data/conversations/<agent>/conversation-titles.json``, keyed
# by bare conversation_id (the per-agent file already scopes it, so a rename
# can never bleed into another agent's lane of the same id). The project
# registry is global: ``<project_root>/data/projects/projects.json``.
# ---------------------------------------------------------------------------


def _title_store(agent: str) -> FlatFileStorage:
    """The seam-backed storage rooted at the neutral conversations dir.

    Tests swap this for a temp-rooted ``FlatFileStorage`` — the storage root is
    the only thing the seam needs to change.
    """
    from paf.capabilities._storage import FlatFileStorage

    return FlatFileStorage(DATA_DIR / "conversations")


def _meta_store(agent: str) -> ConversationMetaStore:
    """One agent's conversation meta (title + project per lane)."""
    return ConversationMetaStore(_title_store(agent), agent)


def _project_store() -> ProjectStore:
    """The global project registry."""
    return default_project_store()


def _session_is_busy(session: Session) -> bool:
    """True if a session has a live turn with an attached subscriber.

    The idle sweeper must not reap a session that is actively streaming to a
    connected client (a live stream can outlive the attach-time touch
    timestamp). A running turn with NO subscriber is an orphan and stays
    reapable — that is the cost guard.
    """
    turn = session.current_turn
    if turn is not None and getattr(turn, "approvals", None) is not None:
        # A turn waiting on a person must not be reaped mid-wait.
        if turn.approvals.pending():
            return True
    return turn is not None and turn.has_subscribers


def _close_session(key: str) -> None:
    """Close + evict one lane (flush spans, drop the worker). Tolerant of races."""
    session = _sessions.pop(key, None)
    _sessions_last_used.pop(key, None)
    _sessions_touched.pop(key, None)
    if session is not None:
        try:
            session.close()
        except Exception:  # noqa: BLE001 - closing must never break the request
            log.exception("close failed for session %s", key)
            session = None


async def _close_idle_loop() -> None:
    """Periodically close lanes idle past ``IDLE_TTL_SECONDS`` (started on startup).

    A session mid-live-stream (a running turn with an attached subscriber) is
    never reaped even if its attach-time touch has gone stale; a running
    turn with no subscriber is an orphan and is reaped (the cost guard), which
    cancels it via ``Session.close()``.
    """
    while True:
        await asyncio.sleep(60)  # sweep every minute
        cutoff = _now() - IDLE_TTL_SECONDS
        stale: list[str] = []
        for key, t in list(_sessions_touched.items()):
            if t >= cutoff:
                continue
            session = _sessions.get(key)
            if session is not None and _session_is_busy(session):
                continue
            stale.append(key)
        for key in stale:
            log.info(
                "closing idle session %s (no activity in %ds)", key, IDLE_TTL_SECONDS
            )
            _close_session(key)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Start the idle sweeper on boot; close every session on shutdown.

    Holds a process-lifetime *anchor* ref on observability so the 30-min idle
    sweeper can never drive the shared OTel provider's ref-count to 0 mid-run.
    If it did, ``shutdown_observability()`` tears the GLOBAL provider down and
    ``trace.set_tracer_provider`` is set-once (a dead provider cannot be
    re-armed) — so every later lane silently loses tracing. The anchor keeps
    refs >= 1 for the process life; the balance in the `finally` releases it on
    a clean shutdown so a genuine process exit still flushes + shuts down.
    """
    from paf.background import _background_runner
    from paf.capabilities._sandbox import LocalProcessExecutor
    from paf.capabilities.scheduled_tasks._queue import ScheduledTaskQueue
    from paf.capabilities.scheduled_tasks._scheduler import ScheduledTaskScheduler
    from paf.capabilities.scheduled_tasks._store import ScheduledTaskStore
    from paf.observability.instrumentation import (
        setup_observability,
        shutdown_observability,
    )

    setup_observability()  # process anchor: refs never hit 0 during idle eviction
    sweeper = asyncio.create_task(_close_idle_loop())

    def _scheduled_store_factory(agent: str) -> ScheduledTaskStore:
        return ScheduledTaskStore(DATA_DIR / "scheduled_tasks", agent=agent)

    global _scheduled_tasks_queue, _scheduled_tasks_scheduler
    _scheduled_tasks_queue = ScheduledTaskQueue(
        store_factory=_scheduled_store_factory,
        run_turn=_scheduled_run_turn,
        executor=LocalProcessExecutor(),
    )
    _scheduled_tasks_scheduler = ScheduledTaskScheduler(
        DATA_DIR / "scheduled_tasks",
        queue=_scheduled_tasks_queue,
    )
    _scheduled_tasks_scheduler.start()
    try:
        yield
    finally:
        global _shutting_down
        _shutting_down = True
        sweeper.cancel()
        await _scheduled_tasks_scheduler.stop()
        for key in list(_sessions.keys()):
            _close_session(key)
        await _background_runner.shutdown()
        shutdown_observability()  # release the anchor (all lanes already closed)


app = FastAPI(title="paf SSE transport", lifespan=_lifespan)

# Narrow CORS for the paf-ui dev server (localhost:3000) + the Tailscale host
# used for phone/other-device access. The browser POSTs cross-origin to this
# :8090 service; without this the frontend fetch is blocked. Keep it minimal —
# no wildcard, only the origins paf-ui actually runs on.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",  # paf-ui dev falls to :3001 while Langfuse holds :3000
        "http://127.0.0.1:3001",
        # Extra origins (for example an HTTPS proxy in front of paf-ui):
        # PAF_EXTRA_ORIGINS="https://paf.example.com,https://other.example".
        *[
            o.strip()
            for o in os.environ.get("PAF_EXTRA_ORIGINS", "").split(",")
            if o.strip()
        ],
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# SSE framing + event serialization
# ---------------------------------------------------------------------------
def _frame(event: str, data: dict[str, Any]) -> str:
    """One SSE frame: ``event: <event>`` + ``data: <json>`` + blank line."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _prompt_view(prompt: str) -> dict[str, Any]:
    """A turn's prompt as the UI shows a user message: ``{text, images}``.

    Same split as ``_serialize_history`` (image descriptions become attachments),
    so a prompt streamed to a late-attaching device looks like the settled one.
    """
    text, images = split_image_blocks(prompt or "")
    view: dict[str, Any] = {"text": text}
    if images:
        view["images"] = images
    return view


def _serialize_turn(ev: TurnStreamEvent) -> tuple[str, dict[str, Any]]:
    """Map a turn event to (sse-event-name, json-payload)."""
    if isinstance(ev, BackgroundMessage):
        return "background_message", {"id": ev.id, "text": ev.text}
    if isinstance(ev, StreamEvent):
        return ev.kind, {
            "text": ev.text,
            "tool_name": ev.tool_name or None,
            "args": ev.args or None,
            "step_id": ev.step_id or None,
        }
    if isinstance(ev, ToolRunning):
        return "tool_running", {"tool_name": ev.tool_name, "step_id": ev.step_id}
    if isinstance(ev, ToolError):
        return "tool_error", {"step_id": ev.step_id, "error": ev.error}
    if isinstance(ev, ApprovalRequested):
        return "approval_requested", _approval_payload(ev.request)
    if isinstance(ev, ApprovalResolved):
        return "approval_resolved", {
            "approval_id": ev.approval_id,
            "step_id": ev.tool_call_id,
            "tool_name": ev.tool_name,
            "outcome": ev.outcome,
            "actor": ev.actor,
            "note": ev.note,
        }
    return "unknown", {"raw": repr(ev)}


def _approval_payload(req: ApprovalRequest) -> dict[str, Any]:
    """An approval request for the UI. ``step_id`` is the tool call's step id, so
    the card can sit on the tool row it belongs to."""
    return {
        "approval_id": req.id,
        "step_id": req.tool_call_id,
        "tool_name": req.tool_name,
        "args": req.args,
        "reason": req.reason,
        "preview": req.preview,
        "created_at": req.created_at,
        "expires_at": req.expires_at,
        "conversation_id": req.conversation_id,
    }


def _task_frame(got: Any) -> tuple[str, dict[str, Any]] | None:
    """Map a ProcessEvent -> `task:` SSE frame. Returns None when the event is
    the stream-termination sentinel (None)."""
    if got is None:
        return None
    status = getattr(got.status, "value", got.status)
    return (
        "task",
        {
            "id": got.id,
            "label": got.label,
            "status": status,
            "progress": got.progress,
            "detail": got.detail,
            "lines": list(got.lines),
        },
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> dict[str, bool]:
    """Liveness probe for the systemd unit / load balancer / UI boot check."""
    return {"ok": True}


def _serialize_plan_items(items: list[Any]) -> list[dict[str, Any]]:
    """Serialize plan items to the UI shape ({id, content, status, ...})."""
    return [
        {
            "id": getattr(i, "id", ""),
            "content": getattr(i, "content", ""),
            "status": getattr(i, "status", "pending"),
            "active_form": getattr(i, "active_form", "") or "",
            "parent_id": getattr(i, "parent_id", None),
            "depends_on": list(getattr(i, "depends_on", []) or []),
            "note": getattr(i, "note", "") or "",
        }
        for i in items
    ]


async def _plan_snapshot(scoped_cid: str) -> dict[str, Any]:
    """Read the authoritative plan for a scoped conversation id.

    Uses the SAME FilePlanStore seam as the agent's producer (same root +
    scoped cid + shared emitter key), so this endpoint and the agent's writes
    can never point at different files. Returns empty list when no plan exists.
    """
    items, meta = await plan_snapshot(scoped_cid)
    return {"items": _serialize_plan_items(items), "goal": meta.goal, "note": meta.note}


def _serialize_history(msgs: list[Any]) -> list[dict[str, Any]]:
    """Flatten restored pydantic-ai messages into UI-shaped history entries.

    A ``ModelRequest`` with a real string ``UserPromptPart`` is a user turn.
    A ``ModelResponse`` becomes a structured assistant turn: a ``log`` array of
    ``thinking`` / ``tool`` / ``text`` entries (mirroring the live turn's
    ``TurnLogEntry``) so restored turns render the full timeline — thinking
    blocks, per-tool rows, and the final answer — not just the final text.
    """
    out: list[dict[str, Any]] = []
    for msg in msgs:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and part.content
                ):
                    text, images = split_image_blocks(part.content)
                    entry: dict[str, Any] = {"role": "user", "text": text}
                    if images:
                        entry["images"] = images
                    out.append(entry)
        elif isinstance(msg, ModelResponse):
            log: list[dict[str, Any]] = []
            # Coalesce consecutive ThinkingParts into one block (they stream in
            # many small pieces, matching how the live UI groups by "chunk").
            pending_thinking: list[str] = []
            for part in msg.parts:
                if isinstance(part, ThinkingPart) and isinstance(part.content, str):
                    if part.content:
                        pending_thinking.append(part.content)
                    continue
                if pending_thinking:
                    log.append(
                        {"kind": "thinking", "text": "\n\n".join(pending_thinking)}
                    )
                    pending_thinking = []
                if isinstance(part, TextPart) and isinstance(part.content, str):
                    if part.content:
                        log.append({"kind": "text", "text": part.content})
                elif isinstance(part, ToolCallPart):
                    log.append(
                        {
                            "kind": "tool",
                            "stepId": f"h-{part.tool_call_id}",
                            "toolName": part.tool_name,
                            "args": part.args,
                            "status": "done",
                            "result": None,
                        }
                    )
                elif isinstance(part, ToolReturnPart):
                    # Fill in the result/error on the last matching tool entry.
                    for e in reversed(log):
                        if (
                            e.get("kind") == "tool"
                            and e.get("toolName") == part.tool_name
                            and e.get("stepId") == f"h-{part.tool_call_id}"
                        ):
                            if part.outcome.is_error():
                                e["status"] = "error"
                                e["error"] = str(part.content)
                            else:
                                e["result"] = (
                                    part.content
                                    if isinstance(part.content, (str, int, float, bool))
                                    or part.content is None
                                    else str(part.content)
                                )
                            break
            if pending_thinking:
                log.append({"kind": "thinking", "text": "\n\n".join(pending_thinking)})
            if log:
                out.append({"role": "assistant", "log": log})
    return out


@app.get("/api/conversations/{conversation_id}/plan")
async def conversation_plan(
    conversation_id: str, agent: str = DEFAULT_AGENT
) -> dict[str, Any]:
    """Authoritative plan snapshot for a conversation (source of truth).

    Reads the per-conversation ``FilePlanStore`` via the same seam the agent's
    own producer uses (same root + scoped cid + shared emitter key), so this
    endpoint and the agent's writes can never drift apart. The sidebar loads
    this on conversation switch / turn-settle / page refresh; live mid-turn
    ticks ride the ``plan`` SSE frames on ``/api/chat`` instead.

    Returns real ids/statuses; ``items: []`` when the conversation has no plan.
    """
    session = await _get_session(conversation_id, agent)
    scoped = session.scoped_id(conversation_id) or conversation_id
    snapshot = await _plan_snapshot(scoped)
    return {
        "conversation_id": conversation_id,
        "agent": agent,
        **snapshot,
        "item_count": len(snapshot["items"]),
    }


@app.get("/api/conversations/{conversation_id}/history")
async def conversation_history(
    conversation_id: str, agent: str = DEFAULT_AGENT
) -> dict[str, Any]:
    """Return the prior turns for a conversation (server-authoritative history).

    Restores the lane's prior messages from the store via the shared session
    registry (same {profile}:{cid} scoping + resume as /api/chat), then flattens
    them to ``[{role, text}]`` for the UI to render on load. Cheap when there is
    no prior history (``messages: []``).
    """
    session = await _get_session(conversation_id, agent)
    restored = await session.restore()
    return {
        "conversation_id": conversation_id,
        "messages": _serialize_history(session.history),
        "restored": restored,
    }


def _last_prompt(session: Session) -> str | None:
    """Best-effort last user prompt from a session's history (None if none)."""
    try:
        for msg in reversed(session.history):
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(
                        part.content, str
                    ):
                        # Title from the user's words, not an image description.
                        text, images = split_image_blocks(part.content)
                        if not text and images:
                            text = "[image] " + images[0]["name"]
                        return text[:120]
    except Exception:  # noqa: BLE001 - title is sugar; never fail a list
        return None
    return None


@app.get("/api/conversations")
async def list_conversations(agent: str = DEFAULT_AGENT) -> dict[str, Any]:
    """List known conversation lanes for the left sidebar, newest first.

    Returns id + last user prompt + last-activity time + ``running`` (a turn is in
    flight on the server). The result is a UNION of
    two sources so a sidebar survives daemon restarts:

    1. The live in-memory registry (current titles / last-activity, real-time).
    2. The persisted step store (``FileStepStore.list_runs``), grouped by
       conversation id — this is what makes idle/restarted lanes still appear.
       Only lanes scoped to this agent's profile (``<profile>:<cid>``) are
       included so CLI/smoke/benchmark/UUID lanes in the shared store are not
       surfaced.
    """
    profile_name = getattr(_profile_for(agent), "name", agent)
    agent_prefix = f"{agent}:"

    by_lane: dict[str, dict[str, Any]] = {}

    # 1. Live registry (real-time titles / activity).
    for key, last in _sessions_last_used.items():
        if not key.startswith(agent_prefix):
            continue
        conversation_id = key[len(agent_prefix) :]
        session = _sessions.get(key)
        by_lane[conversation_id] = {
            "conversation_id": conversation_id,
            "agent": agent,
            "title": _last_prompt(session) if session is not None else None,
            "updated_at": last,
        }

    # 2. Persisted store backstop (durability across restarts).
    try:
        for lane_id, started in (await persisted_lanes(profile_name)).items():
            cur = by_lane.get(lane_id)
            if cur is not None and (cur.get("updated_at") or 0) >= started:
                continue  # live registry already has this lane, at least as fresh
            # A lane only read since boot has a live session (and so a last
            # prompt) but no live activity; otherwise show the id so persisted
            # lanes are identifiable, not a generic placeholder.
            session = _sessions.get(agent_prefix + lane_id)
            by_lane[lane_id] = {
                "conversation_id": lane_id,
                "agent": agent,
                "title": (_last_prompt(session) if session is not None else None)
                or lane_id,
                "updated_at": started,
            }
    except Exception:  # noqa: BLE001 - store scan must never break the endpoint
        log.warning("store backstop scan failed", exc_info=True)

    out = list(by_lane.values())

    # Which lanes have a turn running on the server right now, regardless of which
    # device started it — so every client's sidebar can show a lane as running.
    for lane in out:
        session = _sessions.get(agent_prefix + lane["conversation_id"])
        lane["running"] = (
            session is not None and getattr(session, "current_turn", None) is not None
        )

    # 3. Overlay user-set meta (conversation-titles.json) — the user's rename
    #    always wins over the auto-derived title, and survives daemon restarts;
    #    the assigned project (if any) rides along on every lane.
    overlay_meta(out, _meta_store(agent).load())
    for lane in out:
        if not lane.get("title"):
            lane["title"] = "New conversation"
    out.sort(key=lambda c: c.get("updated_at") or 0, reverse=True)
    return {"conversations": out}


@app.post("/api/conversations")
async def create_conversation(
    agent: str = DEFAULT_AGENT, project: str | None = None
) -> dict[str, Any]:
    """Allocate a fresh conversation lane id for the \"New conversation\" flow.

    The session itself is lazily created on first /api/chat; here we just mint a
    stable id and register its last-used timestamp so it appears in the list.
    ``project`` (optional) assigns the new lane to a registered project.
    """
    if project:
        _require_assignable_project(project, agent)
    conversation_id = f"paf-{uuid.uuid4().hex[:12]}"
    key = _session_key(agent, conversation_id)
    _sessions_last_used[key] = _sessions_touched[key] = _now()
    if project:
        _meta_store(agent).set_project(conversation_id, project)
    return {"conversation_id": conversation_id, "agent": agent, "project": project}


def _require_assignable_project(slug: str, agent: str) -> None:
    """404 for an unknown project, 400 for an archived one."""
    entry = _project_store().get(slug)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown project {slug!r}"
        )
    if entry.get("archived"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"project {slug!r} is archived",
        )

    try:
        project_root(slug, spec_project_root_policy(agent), _project_store())
    except ProjectRootError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/conversations/{conversation_id}")
async def update_conversation(
    conversation_id: str, body: dict[str, Any], agent: str = DEFAULT_AGENT
) -> dict[str, Any]:
    """Set (or clear) a conversation's title, project, and/or hidden flag, durably.

    Persists to the per-agent ``conversation-titles.json`` sidecar under
    ``data/conversations/<agent>/`` — kept OUT of ``data/memory/`` — so a change
    is exclusive to one agent's lane and survives restarts. Each field is
    applied only when its key is present:

    - ``title``: a non-empty title replaces the derived one; an empty string
      clears it back to the auto-derived title (the project is kept).
    - ``project``: a registered, non-archived project slug assigns it; ``null``
      or ``""`` unassigns. Assignment affects memory extraction from here on.
    - ``hidden``: true hides the lane from the default sidebar view; false
      shows it again. Nothing is deleted.
    """
    if not any(k in body for k in ("title", "project", "hidden")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="title, project, or hidden required",
        )
    if "title" in body and body["title"] is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="title must be a string"
        )

    project: str | None = None
    if "project" in body:
        project = str(body["project"] or "").strip() or None
        if project is not None:
            _require_assignable_project(project, agent)

    store = _meta_store(agent)
    saved = store.get(conversation_id)
    if "title" in body:
        saved = store.set_title(conversation_id, str(body["title"]))
    if "project" in body:
        saved = store.set_project(conversation_id, project)
    if "hidden" in body:
        saved = store.set_hidden(conversation_id, bool(body["hidden"]))

    return {
        "conversation_id": conversation_id,
        "agent": agent,
        "title": saved.get("title") or None,
        "project": saved.get("project") or None,
        "hidden": bool(saved.get("hidden")),
    }


# ---------------------------------------------------------------------------
# Projects — the user's registry (create / list / edit / archive)
# ---------------------------------------------------------------------------


@app.get("/api/projects")
async def list_projects(include_archived: bool = False) -> dict[str, Any]:
    """Registered projects, sorted by name; archived ones only when asked."""
    return {"projects": _project_store().list(include_archived=include_archived)}


@app.post("/api/projects", status_code=status.HTTP_201_CREATED)
async def create_project(body: dict[str, Any]) -> dict[str, Any]:
    """Register a project. The slug is derived from ``name`` and never changes."""
    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="name required"
        )
    try:
        return _project_store().create(
            name, str(body.get("description") or ""), root=body.get("root")
        )
    except ProjectExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"project {exc.args[0]!r} already exists",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@app.patch("/api/projects/{slug}")
async def update_project(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """Edit a project's name/description, or (un)archive it. Never deletes."""
    if not any(k in body for k in ("name", "description", "archived", "root")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="name, description, archived, or root required",
        )
    name, description, archived = (
        body.get("name"),
        body.get("description"),
        body.get("archived"),
    )
    try:
        return _project_store().update(
            slug,
            name=None if name is None else str(name),
            description=None if description is None else str(description),
            archived=None if archived is None else bool(archived),
            root=body.get("root"),
        )
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown project {slug!r}"
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@app.get("/api/conversations/{conversation_id}/tasks")
async def conversation_tasks(
    conversation_id: str, agent: str = DEFAULT_AGENT
) -> dict[str, Any]:
    """Background-task history for a conversation, newest first.

    Background tasks (thread summarizer, memory consolidation + review) can
    finish AFTER the turn's SSE stream closes, so a failure is never visible on
    the live turn channel. This endpoint lets a UI query "did anything fail for
    this conversation" — on load, on turn-end, or on-demand — and surface e.g.
    ``status: error`` rows with their ``detail``. Rows are advisory/transient
    (kept in the session registry only), not a durable audit log.
    """
    session = await _get_session(conversation_id, agent)
    bg = session.background
    scoped_cid = session.scoped_id(conversation_id) or conversation_id
    tasks = bg.task_history(scoped_cid) if bg is not None else []
    return {
        "conversation_id": conversation_id,
        "agent": agent,
        "tasks": [
            {
                "id": t.id,
                "label": t.label,
                "status": t.status,
                "progress": t.progress,
                "detail": t.detail,
                "updated_at": t.updated_at,
            }
            for t in tasks
        ],
    }


@app.get("/api/processes/stream")
async def processes_stream(
    request: Request,
    conversation_id: str | None = None,
    agent: str = DEFAULT_AGENT,
    lane: Literal["agent", "conversation"] = "conversation",
) -> StreamingResponse:
    """Long-lived, turn-independent SSE feed of background processes/lifecycle.

    Decoupled from ``/api/chat``: background ``task:`` frames are not merged
    into the turn stream — they ride this dedicated feed instead, which opens
    ONCE per lane
    and stays open as long as the client wants, with no turn-end sentinel.

    Lane-aware: ``lane=agent`` streams the shared per-agent lane (memory
    consolidation + review, keyed by ``agent``, no conversation); ``lane=
    conversation`` streams one conversation's lane (thread summarizer, keyed by
    ``conversation_id``). A consumer subscribes to each lane it wants,
    separately.

    Wire contract is identical to the old in-turn ``task:`` frames (id / label /
    status / progress / detail / updated_at), so the adapter and ProcessesPanel
    consume them unchanged. On connect we first restore the lane's current task
    history (terminal rows, e.g. a finished/failed summarizer), then subscribe
    for live transitions (queued -> running -> done|error|skipped).
    """
    return _process_response(_process_feed, conversation_id, agent, lane, request)


def _process_response(
    feed: Callable[..., AsyncIterator[str]],
    conversation_id: str | None,
    agent: str,
    lane: str,
    request: Request,
) -> StreamingResponse:
    """Adapter from a lane-scoped feed generator to an SSE StreamingResponse."""

    async def gen() -> AsyncIterator[str]:
        session = await _get_session(conversation_id, agent)
        bg = session.background
        if bg is None:
            return
        if lane == "agent":
            lane_bg = bg.agent
            scope: str | None = None
        else:
            lane_bg = bg.conversation
            scope = session.scoped_id(conversation_id) or conversation_id
        if lane_bg is None:
            return
        # A conversation feed that connects while a turn runs (a reconnect
        # missed its live `turn:` frame) is told to re-attach.
        has_turn = (
            (lambda: session.current_turn is not None)
            if lane == "conversation"
            else None
        )
        async for frame in feed(lane_bg, scope, request, has_turn=has_turn):
            yield frame

    return StreamingResponse(gen(), media_type="text/event-stream")


PROCESS_FEED_KEEPALIVE_SECONDS = 15.0
"""Idle seconds before the process feed sends an SSE keepalive comment."""


def _process_feed(
    bg: Any,
    scope: str | None,
    request: Request,
    *,
    has_turn: Callable[[], bool] | None = None,
) -> AsyncIterator[str]:
    """Stream background-process frames for one lane, never tying to a turn.

    On connect: restore the lane's current task history (terminal + active
    rows), then subscribe to the lane coordinator for live transitions. The
    feed stays open until the client disconnects — no turn-end sentinel.
    ``scope`` is the conversation id for the conversation lane, or None for the
    agent lane (which reads all agent-scoped rows).

    ``turn:`` frames are live-only, so a client that was reconnecting when one
    fired would never re-attach. Once subscribed, the feed sends one ``turn:``
    frame if ``has_turn()`` reports a running turn. While idle it sends an SSE
    comment every :data:`PROCESS_FEED_KEEPALIVE_SECONDS`, so a dropped
    connection is noticed (and reconnected) rather than silently missing frames.
    """

    async def _inner() -> AsyncIterator[str]:
        q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        closed = {"v": False}

        def _publish(frame: tuple[str, dict[str, Any]] | None) -> None:
            if frame is None or closed["v"]:
                return
            q.put_nowait(frame)

        # 1. Restore terminal + active history first (so a late-joining tab sees
        #    the full current state, not just live deltas).
        if bg is not None:
            for task in bg.task_history(scope):
                _publish(
                    (
                        "task",
                        {
                            "id": task.id,
                            "label": task.label,
                            "status": task.status,
                            "progress": task.progress,
                            "detail": task.detail,
                            "lines": list(task.lines),
                        },
                    )
                )

        # 1b. Always-on "idle" snapshot of the 3 background jobs so the panel is
        # never empty: consolidation / review / summarizer show their idle state +
        # count + reason even when nothing is running. Rows use STABLE job ids so
        # a later live transition (queued/running/done) coalesces over the idle
        # row instead of duplicating it. Re-published on a slow heartbeat so the
        # countdown ticks and a completed run returns its row to idle.
        async def _publish_idle() -> None:
            if bg is None:
                return
            try:
                idle = await bg.job_status_summary(scope)
                for st in idle:
                    _publish(
                        (
                            "task",
                            {
                                "id": st.id,
                                "label": st.label,
                                "status": st.status,
                                "progress": st.progress,
                                "detail": st.detail,
                                "lines": list(st.lines),
                                "last": st.last,
                                "last_at": st.last_at,
                            },
                        )
                    )
            except Exception:
                log.warning("idle process snapshot failed", exc_info=True)

        await _publish_idle()

        # 1c. Restore this conversation's shell background processes. Shell rows
        #     live in the durable shell store (NOT the coordinator's
        #     task_history restored above), so a reconnect must read them here
        #     or a running / recently-finished shell process would vanish after
        #     a refresh or conversation switch. Agent lane has no scope -> skip.
        if scope is not None and bg is not None:
            for frame in task_frames(bg.agent_name, scope):
                _publish(("task", frame))

        # No wall-clock heartbeat: every background job is TURN-gated, so task
        # events (SKIPPED/PROCESSING) already fire on every ``after_turn`` and
        # the subscriber below refreshes the panel live. The only residue a timer
        # previously covered was returning a *completed* run's row back to idle;
        # that is handled explicitly when a task reaches a terminal state.

        # 2. Subscribe for live events on the shared per-agent emitter, filtered
        #    to THIS lane/scope. The emitter is per-agent (both lanes of an agent
        #    share one bus), so we filter: an agent-lane feed keeps only agent
        #    events; a conversation-lane feed keeps only that conversation's
        #    events. The durable store read above (task_history) is the reconnect
        #    history; the emitter is live-only. When a task reaches a TERMINAL
        #    state we also re-publish the idle snapshot so its stable row returns
        #    to idle (a completed fold no longer shows as running).
        emitter = None
        sub = None
        if bg is not None:
            emitter = get_agent_emitter(bg.agent_name)
            lane = bg.lane or "agent"

            def _matches(ev) -> bool:
                if lane == "agent":
                    return ev.lane == "agent"
                return ev.lane == "conversation" and ev.scope == scope

            def _on_task(ev) -> None:
                if not _matches(ev):
                    return
                # A turn_started event is a re-attach signal, not a process row:
                # forward it as a `turn:` frame so the UI can rejoin and stream
                # the detached notify turn.
                if getattr(ev.status, "value", ev.status) == "turn_started":
                    _publish(("turn", {"run_id": ev.id}))
                    return
                _publish(_task_frame(ev))
                if getattr(ev.status, "value", ev.status) in (
                    "done",
                    "error",
                    "skipped",
                ):
                    task = asyncio.create_task(_publish_idle())
                    task.add_done_callback(
                        lambda t: (
                            t.exception()
                            if not t.cancelled() and t.exception()
                            else None
                        )
                    )

            sub = emitter.on_any(_on_task)
            if has_turn is not None and has_turn():
                _publish(("turn", {"run_id": "running"}))

        # Watch for the client disconnecting. This feed is intentionally
        # never-ending ("no turn-end sentinel"), so without a disconnect signal
        # it pins the SSE socket open forever — and uvicorn's graceful shutdown
        # waits on open connections until systemd's TimeoutStopSec SIGKILLs the
        # process (the ~90s restart stalls). When the client goes away, publish
        # the None sentinel so the loop ends via the same path as a natural stop.
        async def _watch_disconnect() -> None:
            try:
                while not await request.is_disconnected():
                    await asyncio.sleep(0.5)
            except Exception:  # noqa: BLE001 - a broken watch must not panic
                pass
            # Put the None sentinel DIRECTLY on the queue — NOT via _publish,
            # which deliberately swallows `None` (its guard is `frame is None ->
            # return`, meant to stop stray end-signals, but ours is the real one).
            q.put_nowait(None)

        disconnect_watcher = asyncio.create_task(_watch_disconnect())

        try:
            while True:
                try:
                    frame = await asyncio.wait_for(
                        q.get(), timeout=PROCESS_FEED_KEEPALIVE_SECONDS
                    )
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if frame is None:
                    break
                yield _frame(*frame)
        finally:
            disconnect_watcher.cancel()
            closed["v"] = True
            if sub is not None and emitter is not None:
                try:
                    emitter.off_any(sub)  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001 - best-effort teardown
                    log.warning(
                        "processes_stream subscriber teardown failed", exc_info=True
                    )

    return _inner()


def _turn_frames(
    session: Session,
    prompt: str,
    conversation_id: str,
    request: Request,
    *,
    rejoin: bool = False,
) -> AsyncIterator[str]:
    """Subscribe to one Session-owned turn, forwarding its events as SSE.

    The turn starts (or re-attaches to) on the Session via ``start_turn`` and
    runs in a background task OWNED BY THE SESSION — not by this request. This
    generator is a *subscriber*: on client disconnect it detaches (stops
    writing to the dead socket) but the turn keeps running server-side, so a
    returning client can re-attach. Cancellation is exclusively the explicit
    ``POST /api/cancel``.

    ``rejoin=True`` is the refresh/visibility re-attach: attach to the in-flight
    turn if one is running (the prompt is ignored), else yield an EMPTY stream
    without starting a new turn — the client renders settled history instead.

    Background / maintenance work (``task:`` frames) is NOT mixed in here — it
    lives on its own dedicated ``GET /api/processes/stream`` feed so it never
    interleaves into the turn's content stream (which could split a thinking
    block mid-token). See the Unified-Background-Process-Feed-Spec.
    """

    async def _inner() -> AsyncIterator[str]:
        out_q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        _scoped = getattr(session, "scoped_id", None)
        scoped_cid = (
            _scoped(conversation_id) if _scoped is not None else None
        ) or conversation_id

        if rejoin:
            # Refresh/visibility re-attach: subscribe to the in-flight turn if
            # one is running; otherwise yield an empty stream (the client
            # renders history) WITHOUT starting a new turn.
            handle = session.current_turn
            if handle is None:
                return
            # Lead with the question being answered: a device that attaches mid-turn
            # (the other one, or after a refresh) never saw it, and history only
            # gains the user message when the turn settles.
            view = _prompt_view(getattr(handle, "prompt", ""))
            if view["text"] or view.get("images"):
                out_q.put_nowait(("prompt", view))
        else:
            # Start (or re-attach to) the Session-owned turn. If a turn is
            # already running on this lane, start_turn returns that running
            # handle and the prompt is ignored (re-attach, per the durable-turns
            # design).
            # A browser is a person who can answer approval requests, so the
            # turn is interactive (scheduled and notify turns are not).
            starting = getattr(session, "current_turn", None) is None
            handle = session.start_turn(
                prompt, conversation_id=conversation_id, interactive=True
            )
            if starting:
                # Tell the OTHER devices watching this conversation that a turn
                # began, so they attach and stream it live (the same signal a
                # background turn sends). This device is already streaming it, and
                # its own re-attach no-ops on a running lane.
                await _emit_turn_started(
                    getattr(session, "agent_name", ""), scoped_cid, uuid.uuid4().hex[:8]
                )

        async def _on_plan(_ev: Any) -> None:
            # Full-snapshot per mutation (Plan-Live-Sidebar-Spec): read the
            # authoritative store and push the whole items array. Idempotent
            # against dropped/out-of-order frames; the panel is always a direct
            # mirror of server truth with zero client merge logic.
            try:
                snapshot = await _plan_snapshot(scoped_cid)
            except Exception:  # noqa: BLE001 - a subscriber must never break the turn
                log.warning("plan snapshot for %s failed", scoped_cid, exc_info=True)
                return
            out_q.put_nowait(("plan", snapshot))

        # Observe the conversation's shared plan emitter (the SAME emitter the
        # agent's FilePlanStore writes through, via _registry). Any plan
        # mutation → a snapshot frame lands on the turn stream, mid-turn.
        emitter = get_plan_emitter(scoped_cid)
        plan_registrations: list[tuple[PlanEventType, Any]] = [
            (t, emitter.on(t, _on_plan)) for t in PlanEventType
        ]

        async def _forward_turn() -> None:
            # Forward the Session-owned turn's events as SSE frames from the
            # subscriber's attach point onward. A turn that ended in error has
            # handle.error set -> surface an error frame before the end.
            async for ev in handle.subscribe():
                await out_q.put(_serialize_turn(ev))
            if handle.error is not None:
                from paf.errors import model_error_detail

                await out_q.put(("error", {"detail": model_error_detail(handle.error)}))
            await out_q.put(None)  # sentinel: turn stream finished

        # Watch for the client disconnecting: end THIS SSE stream (detach the
        # subscriber) but leave the Session-owned turn running so a re-attach
        # can pick it up. Without it, the generator pins the socket open until
        # the turn finishes (uvicorn graceful shutdown waits on it).
        async def _watch_disconnect() -> None:
            try:
                while not await request.is_disconnected():
                    await asyncio.sleep(0.5)
            except Exception:  # noqa: BLE001 - a broken watch must not panic
                pass
            out_q.put_nowait(None)

        forward = asyncio.create_task(_forward_turn())
        disconnect_watcher = asyncio.create_task(_watch_disconnect())
        try:
            while True:
                item = await out_q.get()
                if item is None:
                    break  # turn finished OR client disconnected -- close the stream
                yield _frame(*item)
        finally:
            for evt_type, cb in plan_registrations:
                emitter.off(evt_type, cb)
            # Detach only: cancel the subscriber tasks. The Session-owned turn
            # (handle) keeps running — NO session.cancel() here.
            forward.cancel()
            disconnect_watcher.cancel()
            await asyncio.gather(forward, disconnect_watcher, return_exceptions=True)

    return _inner()


# --- image uploads ---------------------------------------------------------
# Images live on disk (data/uploads, content-addressed) and are described once
# by the agent spec's vision model (`visual.model`), starting at upload time.
# On send, each description is appended to the user's text as an <image> block,
# so the text-only main model reads it and the history stays text.
_uploads = UploadStore()
_describer = Describer(_uploads)


def _upload_view(meta: UploadMeta, model: str | None) -> dict[str, Any]:
    """An upload record for the UI, with its description status."""
    if model and _describer.pending(meta.id, model):
        state = "describing"
    elif meta.description is not None and meta.description_model == model:
        state = "ready"
    elif meta.error is not None:
        state = "error"
    elif meta.description is not None:
        state = "ready"  # described by an earlier visual model; still usable
    else:
        state = "none"  # not described (no vision model, or never started)
    return {
        **meta.to_dict(),
        "status": state,
        "url": f"/api/uploads/{meta.id}",
    }


@app.post("/api/uploads")
async def upload_image(
    request: Request, agent: str = DEFAULT_AGENT, name: str | None = None
) -> dict[str, Any]:
    """Store an image (raw bytes as the request body) and start describing it.

    Returns the upload record (``id``, size, ``status``…). The description runs
    in the background with the agent's vision model; ``/api/chat`` waits for it.
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )
    try:
        meta = _uploads.save(await request.body(), name)
    except UploadError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
    visual = spec_visual_config(agent)
    if visual["model"]:
        _describer.start(meta.id, visual["model"], visual.get("model_settings"))
    return _upload_view(meta, visual["model"])


@app.get("/api/uploads/{upload_id}")
async def get_upload(upload_id: str) -> FileResponse:
    """The stored original image (content-addressed, so cacheable forever)."""
    meta = _uploads.meta(upload_id)
    path = _uploads.path(upload_id)
    if meta is None or path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown image")
    return FileResponse(
        path,
        media_type=meta.media_type,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/api/uploads/{upload_id}/meta")
async def get_upload_meta(upload_id: str, agent: str = DEFAULT_AGENT) -> dict[str, Any]:
    """The upload record, including its description and status."""
    meta = _uploads.meta(upload_id)
    if meta is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown image")
    return _upload_view(meta, spec_visual_config(agent)["model"])


async def _prompt_with_images(prompt: str, image_ids: list[str], agent: str) -> str:
    """`prompt` plus one described <image> block per uploaded image."""
    visual = spec_visual_config(agent)
    try:
        return await prompt_with_images(
            prompt,
            image_ids,
            model=visual["model"],
            model_settings=visual.get("model_settings"),
            uploads=_uploads,
            describer=_describer,
        )
    except UnknownImageError as e:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"unknown image {e.args[0]}"
        ) from e


@app.post("/api/chat")
async def chat(body: dict[str, Any], request: Request) -> StreamingResponse:
    """Open an SSE stream for one turn on a conversation.

    Body: ``{conversation_id, prompt, images?, agent?, rejoin?}``. ``images`` are
    upload ids (``POST /api/uploads``); their descriptions are appended to the
    prompt before the turn starts (waiting for any still in progress). Returns
    ``text/event-stream`` of TurnStreamEvent frames; forwards ``task:`` frames
    for the background timeline while the stream is open.

    ``rejoin: true`` (used for refresh/visibility re-attach) does NOT require a
    prompt: it attaches to the in-flight turn if one is running on the lane,
    else returns an empty stream without starting a new turn.
    """
    conversation_id = body.get("conversation_id")
    rejoin = bool(body.get("rejoin", False))
    if not conversation_id:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "conversation_id required"
        )
    images = body.get("images") or []
    if not isinstance(images, list) or not all(is_upload_id(i) for i in images):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "images must be upload ids"
        )
    if not rejoin and not body.get("prompt") and not images:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "conversation_id + prompt (or images) required (or rejoin: true)",
        )
    agent = str(body.get("agent", DEFAULT_AGENT))
    prompt = str(body.get("prompt") or "")
    if images and not rejoin:
        prompt = await _prompt_with_images(prompt, images, agent)
    # A rejoin (refresh / visibility re-attach) is a read, not activity.
    session = await _get_session(str(conversation_id), agent, activity=not rejoin)

    frames = _turn_frames(
        session,
        prompt,
        str(conversation_id),
        request,
        rejoin=rejoin,
    )
    return StreamingResponse(frames, media_type="text/event-stream")


@app.post("/api/steer")
async def steer(body: dict[str, Any]) -> dict[str, Any]:
    """Inject a message into a running conversation (``Session.enqueue``)."""
    conversation_id = body.get("conversation_id")
    session = await _get_session(
        str(conversation_id), str(body.get("agent", DEFAULT_AGENT)), activity=True
    )
    enq_id = await session.enqueue(
        str(body.get("content", "")), priority=str(body.get("priority", "asap"))
    )
    return {"enqueue_id": enq_id}


@app.get("/api/conversations/{conversation_id}/approvals")
async def conversation_approvals(
    conversation_id: str, agent: str = DEFAULT_AGENT
) -> dict[str, Any]:
    """Approval requests the conversation's running turn is waiting on.

    For a client that (re)attaches mid-turn: the ``approval_requested`` frame was
    sent before it subscribed. A read: it never creates a session.
    """
    session = _sessions.get(_session_key(agent, conversation_id))
    pending = session.pending_approvals() if session is not None else []
    return {"approvals": [_approval_payload(r) for r in pending]}


@app.post("/api/approvals/{approval_id}")
async def decide_approval(approval_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Approve or deny a pending tool call: ``{decision: approve|deny, note?}``.

    ``agent`` / ``conversation_id`` narrow the lookup; without them every live
    session is searched for the request. The first decision wins: deciding one
    that was already settled (by the CLI, a timeout, a stop) is a 409, and an
    unknown or finished one a 404.
    """
    decision = body.get("decision")
    if decision not in ("approve", "deny"):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "decision must be approve or deny"
        )
    note = body.get("note") or ""
    if not isinstance(note, str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "note must be text")
    agent, cid = body.get("agent"), body.get("conversation_id")
    if isinstance(agent, str) and isinstance(cid, str):
        candidates = [s for s in [_sessions.get(_session_key(agent, cid))] if s]
    else:
        candidates = list(_sessions.values())
    for session in candidates:
        if any(r.id == approval_id for r in session.pending_approvals()):
            approved = decision == "approve"
            if not session.resolve_approval(
                approval_id, approved, note=note[:2000], actor="web"
            ):
                raise HTTPException(status.HTTP_409_CONFLICT, "already decided")
            return {"ok": True, "approved": approved}
    raise HTTPException(status.HTTP_404_NOT_FOUND, "no pending approval with that id")


@app.post("/api/cancel")
async def cancel(body: dict[str, Any]) -> dict[str, Any]:
    """Stop the running turn on a conversation (``Session.cancel``)."""
    conversation_id = body.get("conversation_id")
    session = await _get_session(
        str(conversation_id), str(body.get("agent", DEFAULT_AGENT))
    )
    await session.cancel()
    return {"cancelled": True}


# --- Web Push -------------------------------------------------------------
_push_service_singleton: PushService | None = None


def _push_service() -> PushService:
    """The process-wide push service (store under ``data/push``, VAPID from env).

    Tests swap this for a temp-rooted service with a fake sender.
    """
    global _push_service_singleton
    if _push_service_singleton is None:
        _push_service_singleton = default_push_service(DATA_DIR)
    return _push_service_singleton


def _require_push() -> PushService:
    svc = _push_service()
    if not svc.enabled:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "push is not configured (set PAF_VAPID_* — see scripts/gen_vapid.py)",
        )
    return svc


def _subscription_from(body: dict[str, Any]) -> dict[str, Any]:
    """Accept ``{subscription: {...}}`` or the raw ``PushSubscription.toJSON()``."""
    sub = body.get("subscription", body)
    return sub if isinstance(sub, dict) else {}


@app.get("/api/push/vapid-public-key")
async def push_public_key() -> dict[str, str]:
    """The VAPID public key the browser passes as ``applicationServerKey``."""
    return {"public_key": _require_push().public_key}


@app.post("/api/push/subscribe")
async def push_subscribe(body: dict[str, Any], request: Request) -> dict[str, Any]:
    """Register (or refresh) this device's push subscription, keyed by endpoint."""
    svc = _require_push()
    try:
        svc.store.add(
            _subscription_from(body),
            user_agent=request.headers.get("user-agent", ""),
        )
    except InvalidSubscription as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {"ok": True, "subscriptions": len(svc.store.all())}


@app.post("/api/push/unsubscribe")
async def push_unsubscribe(body: dict[str, Any]) -> dict[str, Any]:
    """Forget a device's subscription (idempotent)."""
    endpoint = _subscription_from(body).get("endpoint")
    if not isinstance(endpoint, str) or not endpoint:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "endpoint required")
    return {"ok": True, "removed": _push_service().store.remove(endpoint)}


@app.post("/api/push/presence")
async def push_presence(body: dict[str, Any]) -> dict[str, bool]:
    """Heartbeat: this device is (or stopped) looking at a conversation.

    Sent every ~10s while the page is visible and focused. Used to skip pushes to
    a device that is already watching; a report expires on its own after 30s.
    """
    endpoint, agent, cid = body.get("endpoint"), body.get("agent"), body.get("cid")
    if not (
        isinstance(endpoint, str) and isinstance(agent, str) and isinstance(cid, str)
    ):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "endpoint, agent and cid required"
        )
    svc = _push_service()
    if svc.store.get(endpoint) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "endpoint is not subscribed")
    svc.presence.report(endpoint, agent, cid, bool(body.get("watching")))
    return {"ok": True}


@app.post("/api/push/test")
async def push_test(body: dict[str, Any]) -> dict[str, Any]:
    """Send a test notification to ONE registered endpoint (the caller's own).

    Never broadcasts: an unauthenticated endpoint must not be able to ping every
    device. The endpoint must already be subscribed.
    """
    svc = _require_push()
    endpoint = _subscription_from(body).get("endpoint")
    if not isinstance(endpoint, str) or not endpoint:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "endpoint required")
    outcome = await svc.send_to(
        endpoint,
        {
            "title": "paf",
            "body": "Test notification — push is working.",
            "tag": "paf-test",
            "url": "/",
        },
        ttl=60,
        urgency="high",
    )
    if outcome is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "endpoint is not subscribed")
    return {"ok": outcome == "sent", "outcome": outcome}


# --- entry point -----------------------------------------------------------
def main(port: int = 8090) -> None:
    """Run the transport standalone (uvicorn). Port 8090 keeps clear of Gradio's :8080."""
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
