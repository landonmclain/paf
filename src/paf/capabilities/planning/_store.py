"""paf-owned plan store protocol (originally copied from pydantic-ai-harness, MIT).

PlanStore protocol plus InMemoryPlanStore and a
flat-file FilePlanStore so plans are inspectable/diffable JSON under
data/plans/<conversation_id>/plan.json.
"""

from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import anyio.to_thread

from paf.capabilities._storage import FlatFileStorage, StorageService
from paf.capabilities.planning._events import PlanEvent, PlanEventEmitter, PlanEventType
from paf.capabilities.planning._types import PlanItem, PlanMeta, TaskStatus


@runtime_checkable
class PlanStore(Protocol):
    """Async CRUD interface over an ordered list of plan steps.

    Bring your own backend by implementing these six methods; the toolset and
    capability depend only on this protocol.
    """

    async def get_items(self) -> list[PlanItem]:
        """Return every step in insertion order."""
        ...  # pragma: no cover

    async def get_meta(self) -> PlanMeta:
        """Return plan-wide context."""
        ...

    async def update_meta(
        self, *, goal: str | None = None, note: str | None = None
    ) -> PlanMeta:
        """Update the specified metadata fields."""
        ...

    async def set_items(self, items: list[PlanItem]) -> None:
        """Replace the whole list with `items`.

        This is a bulk replacement and does not emit `PlanEvent`s -- so the
        `write_plan` tool, which calls it, is event-silent. Applications that
        render off events should also read the plan after a run, or steer the
        model toward the granular tools (`add_task`, `update_task_status`, ...),
        which do emit.
        """
        ...  # pragma: no cover

    async def set_generated(self, items: list[PlanItem]) -> list[PlanItem]:
        """Replace a plan while allocating IDs for new items."""
        ...

    async def get_item(self, item_id: str) -> PlanItem | None:
        """Return the step with `item_id`, or `None`."""
        ...  # pragma: no cover

    async def add_item(self, item: PlanItem) -> PlanItem:
        """Append `item` and return it.

        Ids are unique within a store. An id that is already present raises `ValueError`
        rather than being appended: every reader here resolves an id to the first match, so a
        duplicate would shadow the original and make updates land on one of them at random.
        The SQL stores enforce this with a primary key; the others check.
        """
        ...  # pragma: no cover

    async def add_generated(self, item: PlanItem) -> PlanItem:
        """Allocate an ID and add an item as one operation."""
        ...

    async def update_item(
        self,
        item_id: str,
        *,
        content: str | None = None,
        status: TaskStatus | None = None,
        active_form: str | None = None,
        parent_id: str | None = None,
        depends_on: list[str] | None = None,
        note: str | None = None,
    ) -> PlanItem | None:
        """Apply the non-`None` fields to `item_id`; return the updated step or `None`."""
        ...  # pragma: no cover

    async def remove_item(self, item_id: str) -> bool:
        """Delete `item_id`; return whether it existed."""
        ...  # pragma: no cover


def apply_updates(
    item: PlanItem,
    *,
    content: str | None,
    status: TaskStatus | None,
    active_form: str | None,
    parent_id: str | None,
    depends_on: list[str] | None,
    note: str | None = None,
) -> None:
    """Mutate `item` in place with each non-`None` field."""
    if content is not None:
        item.content = content
    if status is not None:
        item.status = status
    if active_form is not None:
        item.active_form = active_form
    if parent_id is not None:
        item.parent_id = parent_id
    if depends_on is not None:
        item.depends_on = list(depends_on)
    if note is not None:
        item.note = note


def _snapshot(item: PlanItem) -> PlanItem:
    """Return an item detached from the store and other public values."""
    return item.model_copy(deep=True)


def _assign_generated_ids(
    items: list[PlanItem], existing: list[PlanItem], next_id: int
) -> tuple[list[PlanItem], int]:
    """Replace temporary IDs and internal references in deterministic order."""
    existing_ids = {item.id for item in existing}
    unknown = {
        item.id for item in items if "id" in item.model_fields_set
    } - existing_ids
    if unknown:
        raise ValueError(
            f"Unknown task IDs: {', '.join(sorted(unknown))}. Omit IDs for new tasks."
        )
    used = existing_ids | {item.id for item in items if "id" in item.model_fields_set}
    mapping: dict[str, str] = {}
    result = [_snapshot(item) for item in items]
    for item in result:
        if "id" in item.model_fields_set:
            continue
        while f"task-{next_id}" in used:
            next_id += 1
        new_id = f"task-{next_id}"
        mapping[item.id] = new_id
        used.add(new_id)
        item.id = new_id
        next_id += 1
    for item in result:
        if item.parent_id in mapping:
            item.parent_id = mapping[item.parent_id]
        item.depends_on = [mapping.get(dep, dep) for dep in item.depends_on]
    return result, next_id


async def emit_created(emitter: PlanEventEmitter | None, item: PlanItem) -> None:
    """Emit a `created` event when an emitter is attached."""
    if emitter is not None:
        await emitter.emit_plan(
            PlanEvent(event_type=PlanEventType.created, item=_snapshot(item))
        )


async def emit_deleted(emitter: PlanEventEmitter | None, item: PlanItem) -> None:
    """Emit a `deleted` event when an emitter is attached."""
    if emitter is not None:
        await emitter.emit_plan(
            PlanEvent(event_type=PlanEventType.deleted, item=_snapshot(item))
        )


async def emit_mutation(
    emitter: PlanEventEmitter | None, updated: PlanItem, previous: PlanItem | None
) -> None:
    """Emit `updated`, then `status_changed`/`completed` if the status moved."""
    if emitter is None or previous is None:
        return
    await emitter.emit_plan(
        PlanEvent(
            event_type=PlanEventType.updated,
            item=_snapshot(updated),
            previous_state=_snapshot(previous),
        )
    )
    if updated.status != previous.status:
        await emitter.emit_plan(
            PlanEvent(
                event_type=PlanEventType.status_changed,
                item=_snapshot(updated),
                previous_state=_snapshot(previous),
            )
        )
        if updated.status is TaskStatus.completed:
            await emitter.emit_plan(
                PlanEvent(
                    event_type=PlanEventType.completed,
                    item=_snapshot(updated),
                    previous_state=_snapshot(previous),
                )
            )


async def emit_set_items_diff(
    emitter: PlanEventEmitter | None,
    previous: list[PlanItem],
    new_items: list[PlanItem],
) -> None:
    """Emit per-item events for a bulk replace (`set_items`).

    Diffs the previous list against `new_items` by id so a listener (e.g. a UI
    sidebar reacting off ``PlanEvent``s) can reconcile a ``write_plan`` bulk
    replace instead of only the granular tools: ``deleted`` for ids that
    vanished, ``created`` for ids that are new, and ``updated`` (+ status
    events) for ids whose content changed. No-op when no emitter is attached.
    """
    if emitter is None:
        return
    prev_by_id = {item.id: item for item in previous if item.id}
    new_by_id = {item.id: item for item in new_items if item.id}
    for pid, item in prev_by_id.items():
        if pid not in new_by_id:
            await emit_deleted(emitter, item)
    for nid, item in new_by_id.items():
        old = prev_by_id.get(nid)
        if old is None:
            await emit_created(emitter, item)
        elif item != old:
            await emit_mutation(emitter, item, old)


class InMemoryPlanStore:
    """In-process plan storage. The default backend; state is lost on exit."""

    def __init__(self, *, event_emitter: PlanEventEmitter | None = None) -> None:
        self._items: list[PlanItem] = []
        self._meta = PlanMeta()
        self._next_id = 1
        self._emitter = event_emitter

    async def get_meta(self) -> PlanMeta:
        return self._meta.model_copy()

    async def update_meta(
        self, *, goal: str | None = None, note: str | None = None
    ) -> PlanMeta:
        values = self._meta.model_dump()
        if goal is not None:
            values["goal"] = goal
        if note is not None:
            values["note"] = note
        self._meta = PlanMeta.model_validate(values)
        if self._emitter is not None:
            await self._emitter.emit_plan(
                PlanEvent(event_type=PlanEventType.metadata_changed, meta=self._meta)
            )
        return self._meta.model_copy()

    async def get_items(self) -> list[PlanItem]:
        """Return every step in insertion order."""
        return [_snapshot(item) for item in self._items]

    async def set_items(self, items: list[PlanItem]) -> None:
        """Replace the whole list with `items`."""
        self._items = [_snapshot(item) for item in items]

    async def set_generated(self, items: list[PlanItem]) -> list[PlanItem]:
        previous = self._items
        result, self._next_id = _assign_generated_ids(items, previous, self._next_id)
        self._items = result
        await emit_set_items_diff(self._emitter, previous, result)
        return [_snapshot(item) for item in result]

    async def get_item(self, item_id: str) -> PlanItem | None:
        """Return the step with `item_id`, or `None`."""
        item = next((item for item in self._items if item.id == item_id), None)
        return None if item is None else _snapshot(item)

    async def add_item(self, item: PlanItem) -> PlanItem:
        """Append `item` and return it."""
        if any(existing.id == item.id for existing in self._items):
            raise ValueError(f"A step with id {item.id!r} is already in this plan.")
        stored = _snapshot(item)
        self._items.append(stored)
        await emit_created(self._emitter, stored)
        return _snapshot(stored)

    async def add_generated(self, item: PlanItem) -> PlanItem:
        existing = {entry.id for entry in self._items}
        while f"task-{self._next_id}" in existing:
            self._next_id += 1
        item = item.model_copy(update={"id": f"task-{self._next_id}"})
        self._next_id += 1
        return await self.add_item(item)

    async def update_item(
        self,
        item_id: str,
        *,
        content: str | None = None,
        status: TaskStatus | None = None,
        active_form: str | None = None,
        parent_id: str | None = None,
        depends_on: list[str] | None = None,
        note: str | None = None,
    ) -> PlanItem | None:
        """Apply the non-`None` fields to `item_id`; return the updated step or `None`."""
        item = next((item for item in self._items if item.id == item_id), None)
        if item is None:
            return None
        previous = _snapshot(item) if self._emitter is not None else None
        apply_updates(
            item,
            content=content,
            status=status,
            active_form=active_form,
            parent_id=parent_id,
            depends_on=depends_on,
            note=note,
        )
        await emit_mutation(self._emitter, item, previous)
        return _snapshot(item)

    async def remove_item(self, item_id: str) -> bool:
        """Delete `item_id`; return whether it existed."""
        for index, item in enumerate(self._items):
            if item.id == item_id:
                removed = self._items.pop(index)
                await emit_deleted(self._emitter, removed)
                return True
        return False


class FilePlanStore:
    """Flat-file plan storage: one pretty-printed JSON per conversation.

    A thin typed wrapper over the shared ``StorageService`` seam
    (:class:`FlatFileStorage` backend): plans land at ``<root>/<conversation_id>/plan.json``
    (``kind="plan"`` + ``key=conversation_id``), so they are plain, inspectable,
    diffable artifacts (paf's flat-file-first principle) rather than an opaque
    database, and the backend stays swappable without changing this store or the
    toolset.

    Implements the same ``PlanStore`` protocol and ``PlanEventEmitter`` support
    as ``InMemoryPlanStore``. Each blocking ``FlatFileStorage``
    read/write runs on a worker thread under ``anyio.to_thread``.
    """

    #: Artifact ``kind`` under which the whole plan is stored (-> ``plan.json``).
    KIND = "plan"

    def __init__(
        self,
        root: str | os.PathLike[str] = ".agent-plans",
        *,
        conversation_id: str = "default",
        event_emitter: PlanEventEmitter | None = None,
        storage: StorageService | None = None,
    ) -> None:
        self._conversation_id = conversation_id
        # Default backend is the flat-file StorageService; an alternate backend can be
        # dropped in (tests / future SQLite) via `storage`.
        self._storage = storage if storage is not None else FlatFileStorage(Path(root))
        self._emitter = event_emitter
        self._fallback_lock = threading.Lock()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FilePlanStore(conversation_id={self._conversation_id!r})"

    # --- serialization helpers (run on a worker thread) --------------------

    def _load_sync(self) -> list[PlanItem]:
        payload = self._storage.read(self.KIND, self._conversation_id)
        if payload is None:
            return []
        rows = (
            payload.get("items", [])
            if isinstance(payload, dict)
            else cast(list[Any], payload)
        )
        return [PlanItem.model_validate(row) for row in rows]

    def _save_sync(self, items: list[PlanItem], *, next_id: int | None = None) -> None:
        old = self._storage.read(self.KIND, self._conversation_id)
        payload = dict(old) if isinstance(old, dict) else {}
        payload["items"] = [item.model_dump() for item in items]
        if next_id is not None:
            payload["next_task_id"] = next_id
        self._storage.write(
            self.KIND,
            self._conversation_id,
            payload,
        )

    def _get_meta_sync(self) -> PlanMeta:
        payload = self._storage.read(self.KIND, self._conversation_id)
        return PlanMeta.model_validate(
            payload.get("meta", {}) if isinstance(payload, dict) else {}
        )

    def _get_snapshot_sync(self) -> tuple[list[PlanItem], PlanMeta]:
        """Decode items and metadata from one atomic storage read."""
        payload = self._storage.read(self.KIND, self._conversation_id)
        if isinstance(payload, dict):
            rows = payload.get("items", [])
            meta = PlanMeta.model_validate(payload.get("meta", {}))
        else:
            rows = cast(list[Any], payload or [])
            meta = PlanMeta()
        return [PlanItem.model_validate(row) for row in rows], meta

    async def get_snapshot(self) -> tuple[list[PlanItem], PlanMeta]:
        """Return the plan items and metadata from the same stored version."""
        return await anyio.to_thread.run_sync(self._get_snapshot_sync)

    def _update_meta_sync(self, goal: str | None, note: str | None) -> PlanMeta:
        with self._mutation_lock():
            payload = self._storage.read(self.KIND, self._conversation_id)
            data = (
                dict(payload) if isinstance(payload, dict) else {"items": payload or []}
            )
            values = PlanMeta.model_validate(data.get("meta", {})).model_dump()
            if goal is not None:
                values["goal"] = goal
            if note is not None:
                values["note"] = note
            meta = PlanMeta.model_validate(values)
            data["meta"] = meta.model_dump()
            self._storage.write(self.KIND, self._conversation_id, data)
            return meta

    async def get_meta(self) -> PlanMeta:
        return await anyio.to_thread.run_sync(self._get_meta_sync)

    async def update_meta(
        self, *, goal: str | None = None, note: str | None = None
    ) -> PlanMeta:
        meta = await anyio.to_thread.run_sync(self._update_meta_sync, goal, note)
        if self._emitter is not None:
            await self._emitter.emit_plan(
                PlanEvent(event_type=PlanEventType.metadata_changed, meta=meta)
            )
        return meta

    def _get_items_sync(self) -> list[PlanItem]:
        return [_snapshot(item) for item in self._load_sync()]

    def _set_items_sync(self, items: list[PlanItem]) -> None:
        with self._mutation_lock():
            self._save_sync([_snapshot(item) for item in items])

    def _set_generated_sync(
        self, items: list[PlanItem]
    ) -> tuple[list[PlanItem], list[PlanItem]]:
        with self._mutation_lock():
            previous = self._load_sync()
            payload = self._storage.read(self.KIND, self._conversation_id)
            next_id = (
                int(payload.get("next_task_id", 1)) if isinstance(payload, dict) else 1
            )
            result, next_id = _assign_generated_ids(items, previous, next_id)
            self._save_sync(result, next_id=next_id)
            return previous, result

    @contextmanager
    def _mutation_lock(self) -> Iterator[None]:
        """Serialize file mutations across instances and local processes."""
        if not isinstance(self._storage, FlatFileStorage):
            # Custom storage must provide its own concurrency guarantees.
            with self._fallback_lock:
                yield
            return
        path = self._storage._path_for(self.KIND, self._conversation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _get_item_sync(self, item_id: str) -> PlanItem | None:
        item = next((i for i in self._load_sync() if i.id == item_id), None)
        return None if item is None else _snapshot(item)

    def _add_item_sync(self, item: PlanItem) -> PlanItem:
        with self._mutation_lock():
            items = self._load_sync()
            if any(existing.id == item.id for existing in items):
                raise ValueError(f"A step with id {item.id!r} is already in this plan.")
            stored = _snapshot(item)
            items.append(stored)
            self._save_sync(items)
            return stored

    def _add_generated_sync(self, item: PlanItem) -> PlanItem:
        with self._mutation_lock():
            items = self._load_sync()
            payload = self._storage.read(self.KIND, self._conversation_id)
            next_id = (
                int(payload.get("next_task_id", 1)) if isinstance(payload, dict) else 1
            )
            existing = {entry.id for entry in items}
            while f"task-{next_id}" in existing:
                next_id += 1
            stored = item.model_copy(update={"id": f"task-{next_id}"})
            items.append(stored)
            self._save_sync(items, next_id=next_id + 1)
            return stored

    def _update_item_sync(
        self, item_id: str, fields: dict[str, Any]
    ) -> tuple[PlanItem, PlanItem] | None:
        with self._mutation_lock():
            items = self._load_sync()
            item = next((i for i in items if i.id == item_id), None)
            if item is None:
                return None
            previous = _snapshot(item)
            apply_updates(item, **fields)
            self._save_sync(items)
            return previous, _snapshot(item)

    def _remove_item_sync(self, item_id: str) -> bool:
        with self._mutation_lock():
            items = self._load_sync()
            for index, existing in enumerate(items):
                if existing.id == item_id:
                    del items[index]
                    self._save_sync(items)
                    return True
            return False

    # --- async PlanStore protocol ------------------------------------------

    async def get_items(self) -> list[PlanItem]:
        """Return every step in insertion order."""
        return await anyio.to_thread.run_sync(self._get_items_sync)

    async def set_items(self, items: list[PlanItem]) -> None:
        """Replace the whole list with `items`.

        Emits per-item diff events (`created`/`deleted`/`updated`) through the
        attached emitter, so an event-driven sidebar sees a `write_plan` bulk
        replace and not just granular edits. No-op when no emitter is set.
        """
        previous = await self.get_items() if self._emitter is not None else []
        await anyio.to_thread.run_sync(self._set_items_sync, list(items))
        await emit_set_items_diff(self._emitter, previous, list(items))

    async def set_generated(self, items: list[PlanItem]) -> list[PlanItem]:
        previous, result = await anyio.to_thread.run_sync(
            self._set_generated_sync, items
        )
        await emit_set_items_diff(self._emitter, previous, result)
        return [_snapshot(item) for item in result]

    async def get_item(self, item_id: str) -> PlanItem | None:
        """Return the step with `item_id`, or `None`."""
        return await anyio.to_thread.run_sync(self._get_item_sync, item_id)

    async def add_item(self, item: PlanItem) -> PlanItem:
        """Append `item` and return it."""
        stored = await anyio.to_thread.run_sync(self._add_item_sync, item)
        await emit_created(self._emitter, stored)
        return _snapshot(stored)

    async def add_generated(self, item: PlanItem) -> PlanItem:
        stored = await anyio.to_thread.run_sync(self._add_generated_sync, item)
        await emit_created(self._emitter, stored)
        return _snapshot(stored)

    async def update_item(
        self,
        item_id: str,
        *,
        content: str | None = None,
        status: TaskStatus | None = None,
        active_form: str | None = None,
        parent_id: str | None = None,
        depends_on: list[str] | None = None,
        note: str | None = None,
    ) -> PlanItem | None:
        """Apply the non-`None` fields to `item_id`; return the updated step or `None`."""
        result = await anyio.to_thread.run_sync(
            self._update_item_sync,
            item_id,
            dict(
                content=content,
                status=status,
                active_form=active_form,
                parent_id=parent_id,
                depends_on=depends_on,
                note=note,
            ),
        )
        if result is None:
            return None
        previous, item = result
        await emit_mutation(self._emitter, item, previous)
        return _snapshot(item)

    async def remove_item(self, item_id: str) -> bool:
        """Delete `item_id`; return whether it existed."""
        removed = await self.get_item(item_id) if self._emitter is not None else None
        existed = await anyio.to_thread.run_sync(self._remove_item_sync, item_id)
        if existed and removed is not None:
            await emit_deleted(self._emitter, removed)
        return existed
