"""Regression coverage for concurrent file-backed plan mutations."""

import asyncio

from paf.capabilities.planning._store import (
    FilePlanStore,
    InMemoryPlanStore,
)
from paf.capabilities.planning._types import PlanItem, TaskStatus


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


def test_nested_plan_allocates_ids_and_links_children(tmp_path):
    from paf.capabilities.planning import Planning
    from paf.capabilities.planning._toolset import PlanningToolset

    async def run():
        store = FilePlanStore(tmp_path)
        toolset = PlanningToolset(Planning(store=store, enable_subtasks=True))
        reply = await toolset.write_plan(
            None,
            [
                PlanItem(
                    content="parent",
                    subtasks=[PlanItem(content="first"), PlanItem(content="second")],
                )
            ],
        )
        items = await store.get_items()
        assert [item.id for item in items] == ["task-1", "task-2", "task-3"]
        assert [item.parent_id for item in items] == [None, "task-1", "task-1"]
        assert all(f"[{item.id}]" in reply for item in items)
        assert (await store.add_generated(PlanItem(content="next"))).id == "task-4"
        rejected = await toolset.write_plan(
            None, [PlanItem(id="invented", content="bad")]
        )
        assert "Unknown task IDs" in rejected
        assert len(await store.get_items()) == 4
        reply = await toolset.write_plan(
            None,
            [
                PlanItem(
                    id="task-1",
                    content="parent revised",
                    subtasks=[
                        PlanItem(id="task-2", content="first"),
                        PlanItem(content="new child"),
                    ],
                )
            ],
        )
        items = await store.get_items()
        assert [item.id for item in items] == ["task-1", "task-2", "task-5"]
        assert items[2].parent_id == "task-1"
        assert "[task-5]" in reply

    asyncio.run(run())


def test_write_plan_accepts_notes_and_temporary_dependency_refs(tmp_path):
    from paf.capabilities.planning import Planning
    from paf.capabilities.planning._toolset import PlanningToolset

    async def run():
        store = FilePlanStore(tmp_path)
        toolset = PlanningToolset(Planning(store=store, enable_subtasks=True))
        reply = await toolset.write_plan(
            None,
            [
                PlanItem(content="Design", ref="design"),
                PlanItem(
                    content="Build",
                    depends_on=["@design"],
                    subtasks=[PlanItem(content="Implement")],
                ),
            ],
            goal="Build it",
            note="Keep context",
        )
        items = await store.get_items()
        assert items[1].depends_on == [items[0].id]
        assert items[2].parent_id == items[1].id
        assert items[1].status.value == "blocked"
        assert (await store.get_meta()).note == "Keep context"
        rendered = await toolset.read_plan(None)
        assert "Goal: Build it\nPlan note: Keep context\nCurrent plan:\n" in rendered
        assert f"[!] [{items[2].id}] Implement" in await toolset.read_plan(None)
        assert items[2].id not in await toolset.get_available_tasks(None)
        assert "Cannot start" in await toolset.update_task_status(
            None, items[2].id, TaskStatus.in_progress
        )
        assert "Plan updated" in reply
        await toolset.update_task_status(None, items[0].id, TaskStatus.completed)
        assert items[2].id in await toolset.get_available_tasks(None)
        assert "cannot depend" in await toolset.set_dependency(
            None, items[1].id, items[2].id
        )
        bad = await toolset.write_plan(
            None, [PlanItem(content="Bad", depends_on=["@missing"])]
        )
        assert "unknown task ref" in bad
        assert len(await store.get_items()) == 3
        duplicate = await toolset.write_plan(
            None,
            [PlanItem(content="One", ref="same"), PlanItem(content="Two", ref="same")],
        )
        assert "duplicate task ref" in duplicate
        cycle = await toolset.write_plan(
            None,
            [
                PlanItem(
                    content="Parent",
                    ref="parent",
                    depends_on=["@child"],
                    subtasks=[PlanItem(content="Child", ref="child")],
                )
            ],
        )
        assert "ancestor and descendant" in cycle
        assert len(await store.get_items()) == 3
        current = await store.get_items()
        await toolset.write_plan(None, current)
        assert (await store.get_meta()).note == "Keep context"
        await toolset.write_plan(None, await store.get_items(), note="")
        assert (await store.get_meta()).note == ""

    asyncio.run(run())


def test_write_plan_tool_schema_exposes_note_and_refs():
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    from paf.capabilities.planning import Planning

    model = TestModel(call_tools=[])
    Agent(model, capabilities=[Planning(enable_subtasks=True)]).run_sync("hello")
    tools = model.last_model_request_parameters.function_tools
    schema = next(
        tool.parameters_json_schema for tool in tools if tool.name == "write_plan"
    )
    assert "note" in schema["properties"]
    assert "ref" in schema["$defs"]["PlanItem"]["properties"]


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
