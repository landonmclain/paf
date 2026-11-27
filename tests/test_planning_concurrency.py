"""Regression coverage for concurrent file-backed plan mutations."""

import asyncio

from paf.capabilities.planning._store import (
    FilePlanStore,
    InMemoryPlanStore,
)
from paf.capabilities.planning._types import PlanItem


def test_parallel_additions_across_store_instances(tmp_path):
    async def run():
        stores = [FilePlanStore(tmp_path, conversation_id="shared") for _ in range(24)]
        await asyncio.gather(
            *(
                store.add_item(PlanItem(content=f"child {i}", parent_id="parent"))
                for i, store in enumerate(stores)
            )
        )
        items = await stores[0].get_items()
        assert {item.content for item in items} == {f"child {i}" for i in range(24)}

    asyncio.run(run())


def test_generated_ids_are_unique_and_not_reused(tmp_path):
    async def run():
        stores = [FilePlanStore(tmp_path, conversation_id="shared") for _ in range(24)]
        results = await asyncio.gather(
            *(store.add_generated(PlanItem(content="work")) for store in stores)
        )
        assert {item.id for item in results} == {f"task-{n}" for n in range(1, 25)}
        await stores[0].remove_item("task-24")
        reopened = FilePlanStore(tmp_path, conversation_id="shared")
        assert (await reopened.add_generated(PlanItem(content="next"))).id == "task-25"

    asyncio.run(run())


def test_task_notes_round_trip_in_all_stores(tmp_path):
    async def run():
        stores = [
            InMemoryPlanStore(),
            FilePlanStore(tmp_path / "files"),
        ]
        for store in stores:
            item = await store.add_item(PlanItem(content="work", note="finding"))
            assert (await store.get_item(item.id)).note == "finding"
            await store.update_item(item.id, note="next step")
            assert (await store.get_item(item.id)).note == "next step"
            await store.update_item(item.id, note="")
            assert (await store.get_item(item.id)).note == ""

    asyncio.run(run())


def test_rewriting_existing_task_preserves_omitted_note():
    from paf.capabilities.planning import Planning
    from paf.capabilities.planning._toolset import PlanningToolset

    async def run():
        store = InMemoryPlanStore()
        await store.add_item(PlanItem(id="existing", content="work", note="context"))
        toolset = PlanningToolset(Planning(store=store))
        await toolset.write_plan(None, [PlanItem(id="existing", content="revised")])
        assert (await store.get_item("existing")).note == "context"
        await toolset.write_plan(
            None, [PlanItem(id="existing", content="revised", note="")]
        )
        assert (await store.get_item("existing")).note == ""

    asyncio.run(run())


def test_planning_spec_rejects_removed_sqlite_backend():
    import pytest

    from paf.capabilities.planning import Planning

    with pytest.raises(ValueError, match="Unknown planning backend"):
        Planning.from_spec(backend="sqlite")  # type: ignore[arg-type]


def test_file_plan_metadata_survives_task_updates_and_restart(tmp_path):
    async def run():
        store = FilePlanStore(tmp_path)
        item = await store.add_item(PlanItem(content="work"))
        await store.update_meta(goal="Do work", note="Keep context")
        await store.update_item(item.id, note="details")
        await store.set_items(await store.get_items())
        restored = FilePlanStore(tmp_path)
        assert (await restored.get_meta()).goal == "Do work"
        assert (await restored.get_meta()).note == "Keep context"
        await restored.update_meta(goal="")
        assert (await store.get_meta()).goal == ""
        assert (await store.get_meta()).note == "Keep context"

    asyncio.run(run())


def test_plan_metadata_tool_and_events(tmp_path):
    from paf.capabilities.planning import PlanEventEmitter, PlanEventType, Planning
    from paf.capabilities.planning._toolset import PlanningToolset

    async def run():
        emitter = PlanEventEmitter()
        events = []
        emitter.on(PlanEventType.metadata_changed, events.append)
        store = FilePlanStore(tmp_path, event_emitter=emitter)
        toolset = PlanningToolset(Planning(store=store))
        await toolset.write_plan(None, [PlanItem(content="work")], goal="Finish work")
        await toolset.update_plan(None, note="Context")
        assert "Goal: Finish work" in await toolset.read_plan(None)
        assert "Plan note: Context" in await toolset.read_plan(None)
        assert len(events) == 2
        assert events[-1].meta.note == "Context"

    asyncio.run(run())
