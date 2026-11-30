"""Model-facing subagent tools: ``delegate_task``, ``check_task``, ``cancel_task``.

``delegate_task(agent_name, task)`` runs a named leaf to completion and returns
its full output; with ``background=True`` it returns a task id immediately and
the result arrives later as a ``[system]`` notify (when the embedding layer
wires one) or via ``check_task``. Every delegation is recorded in the
conversation's task store and its output saved to a ``.md`` file (see
``_store``). Failures come back as a soft observation (a normal tool result),
never an exception that would abort the parent run.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.toolsets import FunctionToolset

from paf.capabilities.shell._store import ShellCommandStore

from ._background import DEFAULT_MAX_CONCURRENT, OnComplete, background_tasks
from ._roster import Leaf
from ._runner import emit, run_subagent
from ._store import SubagentTaskStore

CHECK_MAX_CHARS = 8000
"""Default page size for ``check_task`` output slices."""

_MAX_TRACKED_RUNS = 64
"""Per-run call counters kept in memory (oldest dropped first)."""


def _soft_failure(agent_name: str, detail: str) -> str:
    return (
        f"Subagent {agent_name!r} failed: {detail}. Treat this as a recoverable "
        f"observation and decide from existing evidence."
    )


class SubagentToolset(FunctionToolset[Any]):
    """Delegation tools over a fixed roster of leaf agents."""

    def __init__(
        self,
        *,
        leaves: dict[str, Leaf],
        processes_root: str | Path,
        agent: str,
        on_complete: OnComplete | None = None,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    ) -> None:
        super().__init__()
        self._leaves = leaves
        self._processes_root = Path(processes_root)
        self._agent = agent
        # Completion hook injected by the embedding layer (the web transport's
        # notify). None (CLI/tests): background results are polled via check_task.
        self._on_complete = on_complete
        self._max_concurrent = max_concurrent
        # run_id -> {leaf name -> delegations this run}; enforces max_calls_per_run.
        self._call_counts: dict[str, dict[str, int]] = {}
        self.add_function(self.delegate_task, name="delegate_task")
        self.add_function(self.check_task, name="check_task")
        self.add_function(self.cancel_task, name="cancel_task")
        self.add_function(
            self.list_background_processes, name="list_background_processes"
        )

    # -- helpers ---------------------------------------------------------------

    def _store(self, ctx: RunContext[Any]) -> SubagentTaskStore:
        return SubagentTaskStore(
            self._processes_root,
            self._agent,
            conversation_id=getattr(ctx, "conversation_id", None),
        )

    def _leaf(self, agent_name: str) -> Leaf:
        leaf = self._leaves.get(agent_name)
        if leaf is None:
            raise ModelRetry(
                f"Unknown subagent {agent_name!r}. Available: "
                f"{', '.join(sorted(self._leaves)) or '(none)'}."
            )
        return leaf

    def _over_budget(self, run_id: str, leaf: Leaf) -> bool:
        """Count this delegation; True when it exceeds the leaf's per-run cap."""
        if leaf.policy.max_calls_per_run is None:
            return False
        counts = self._call_counts.setdefault(run_id, {})
        while len(self._call_counts) > _MAX_TRACKED_RUNS:
            self._call_counts.pop(next(iter(self._call_counts)))
        counts[leaf.name] = counts.get(leaf.name, 0) + 1
        return counts[leaf.name] > leaf.policy.max_calls_per_run

    # -- tools -----------------------------------------------------------------

    async def list_background_processes(self, ctx: RunContext[Any]) -> str:
        """List this conversation's background subagents and shell commands.

        Shows all recorded queued/running work and up to 20 recent completed or
        failed tasks. Status is the latest recorded state, not a liveness probe.
        Use check_task or check_command for results; don't poll in a loop.
        """
        cid = getattr(ctx, "conversation_id", None)
        if not cid:
            return "Background processes are unavailable without a conversation ID."

        subagents = SubagentTaskStore(
            self._processes_root, self._agent, conversation_id=cid, reconcile=False
        )
        records: list[tuple[str, dict[str, Any]]] = [
            ("subagent", rec)
            for rec in subagents.latest_all().values()
            if rec.get("mode") == "background"
        ]
        shell = ShellCommandStore.open(
            str(self._processes_root), self._agent, conversation_id=cid
        )
        latest_shell: dict[str, dict[str, Any]] = {}
        shell_started: dict[str, Any] = {}
        for rec in shell.read_all():
            if rid := rec.get("run_id"):
                shell_started.setdefault(str(rid), rec.get("timestamp"))
                latest_shell[str(rid)] = rec
        records.extend(("shell", rec) for rec in latest_shell.values())

        active: list[str] = []
        finished: list[tuple[str, str]] = []
        now = datetime.now(UTC)
        for kind, rec in records:
            status = str(rec.get("status") or "unknown")
            task_id = str(
                rec.get("task_id") if kind == "subagent" else rec.get("run_id")
            )
            label = str(
                rec.get("agent") if kind == "subagent" else rec.get("command") or ""
            )
            started = (
                rec.get("created_at")
                if kind == "subagent"
                else shell_started.get(task_id)
            )
            elapsed = ""
            if started:
                try:
                    stamp = datetime.fromisoformat(str(started))
                    if stamp.tzinfo is None:
                        stamp = stamp.replace(tzinfo=UTC)
                    elapsed = f", elapsed {max(0, int((now - stamp).total_seconds()))}s"
                except ValueError:
                    pass
            check = "check_task" if kind == "subagent" else "check_command"
            stop = "cancel_task" if kind == "subagent" else "stop_command"
            detail = str(rec.get("detail") or "")[:300]
            if kind == "shell" and rec.get("exit_code") is not None:
                detail = f"exit {rec['exit_code']}"
            line = f"- {kind} {task_id}: {status}{elapsed} — {label[:200]}"
            if detail:
                line += f" ({detail})"
            line += f"; {check}({task_id!r})"
            if status in ("queued", "running"):
                active.append(f"{line}; {stop}({task_id!r})")
            else:
                finished.append(
                    (str(rec.get("updated_at") or rec.get("timestamp") or ""), line)
                )

        if not active and not finished:
            return "No background processes recorded for this conversation."
        finished.sort(key=lambda item: item[0], reverse=True)
        sections = ["Recorded status; running does not guarantee the process is alive."]
        if active:
            sections.append("Active:\n" + "\n".join(active))
        if finished:
            sections.append(
                "Recent finished (up to 20):\n"
                + "\n".join(line for _, line in finished[:20])
            )
        return "\n\n".join(sections)

    async def delegate_task(
        self,
        ctx: RunContext[Any],
        agent_name: str,
        task: str,
        background: bool = False,
    ) -> str:
        """Delegate a self-contained task to a named subagent.

        The subagent runs in its own fresh context and does NOT see this
        conversation, so ``task`` must contain everything it needs — prefer
        passing file paths over pasting content. Every output is saved and can
        be re-read later with ``check_task``.

        Use the default (``background=false``) for short work you need the
        answer to now: the full output is returned. Set ``background=true`` for
        long or independent work: a task id is returned immediately and you get
        a ``[system]`` message with the result when it finishes — do not poll
        ``check_task`` in a loop.

        Args:
            agent_name: Which subagent to run (see the available subagents list).
            task: The complete, self-contained instruction for the subagent.
            background: Run without waiting; the result arrives later.
        """
        leaf = self._leaf(agent_name)
        if background and leaf.policy.background == "never":
            raise ModelRetry(
                f"Subagent {agent_name!r} cannot run in the background; "
                f"call delegate_task with background=false."
            )
        if not background and leaf.policy.background == "required":
            raise ModelRetry(
                f"Subagent {agent_name!r} only runs in the background; "
                f"call delegate_task with background=true."
            )
        if self._over_budget(ctx.run_id or "", leaf):
            return (
                f"Subagent {agent_name!r} reached its call budget "
                f"({leaf.policy.max_calls_per_run} per run). Treat this as a "
                f"recoverable observation and decide from existing evidence."
            )
        store = self._store(ctx)
        if background:
            return await self._start_background(ctx, leaf, task, store)
        rec = store.create(
            agent_name=leaf.name, task=task, mode="sync", parent_run_id=ctx.run_id
        )
        final, output = await run_subagent(rec, leaf, store)
        if output is None:
            return _soft_failure(
                agent_name, str(final.get("detail") or "unknown error")
            )
        return output

    async def _start_background(
        self, ctx: RunContext[Any], leaf: Leaf, task: str, store: SubagentTaskStore
    ) -> str:
        rec = store.create(
            agent_name=leaf.name,
            task=task,
            mode="background",
            parent_run_id=ctx.run_id,
        )
        await emit(store, rec)  # `queued` shows in the feed at once
        background_tasks.launch(
            rec,
            leaf,
            store,
            max_concurrent=self._max_concurrent,
            on_complete=self._on_complete,
        )
        tid = rec["task_id"]
        if self._on_complete is not None:
            return (
                f"Started subagent task {tid} ({leaf.name}) in the background. You "
                f"will get a [system] message with its result when it finishes; do "
                f"not poll check_task."
            )
        return (
            f"Started subagent task {tid} ({leaf.name}) in the background. Poll "
            f"check_task('{tid}') for its result."
        )

    async def check_task(
        self,
        ctx: RunContext[Any],
        task_id: str,
        offset: int = 0,
        max_chars: int = CHECK_MAX_CHARS,
    ) -> str:
        """Get a subagent task's status and (when finished) a page of its output.

        Args:
            task_id: The id of the task (from delegate_task or a completion message).
            offset: Character offset into the output to start from.
            max_chars: Maximum characters of output to return.
        """
        store = self._store(ctx)
        rec = store.get(task_id)
        if rec is None:
            return f"[Error: unknown task id {task_id!r} in this conversation]"
        status = rec.get("status")
        header = f"Task {task_id} ({rec.get('agent')}): {status}"
        if status != "done":
            detail = rec.get("detail")
            return f"{header}" + (f" — {detail}" if detail else "")
        output = store.read_output(task_id)
        if output is None:
            return f"{header} — output file missing ({rec.get('output_path')})"
        total = len(output)
        start = max(0, offset)
        end = min(total, start + max(1, max_chars))
        page = output[start:end]
        more = (
            f"\n\n[... {total - end} more chars; call check_task('{task_id}', "
            f"offset={end})]"
            if end < total
            else ""
        )
        return f"{header} — output chars {start}-{end} of {total}:\n\n{page}{more}"

    async def cancel_task(self, ctx: RunContext[Any], task_id: str) -> str:
        """Cancel a running background subagent task.

        Args:
            task_id: The id returned by a background delegate_task call.
        """
        rec = self._store(ctx).get(task_id)
        if rec is None:
            return f"[Error: unknown task id {task_id!r} in this conversation]"
        if background_tasks.cancel(task_id):
            return f"Cancelling task {task_id} ({rec.get('agent')})."
        return f"Task {task_id} is not running (status: {rec.get('status')})."
