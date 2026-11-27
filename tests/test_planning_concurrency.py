"""Regression coverage for concurrent file-backed plan mutations."""

import asyncio

from paf.capabilities.planning._store import FilePlanStore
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
