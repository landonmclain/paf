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
