"""paf-owned planning types (originally copied from pydantic-ai-harness, MIT).

PlanItem, TaskStatus, PlanStatusUpdate -- the data model for the model-owned
task plan.
"""

from __future__ import annotations

from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):  # noqa: UP042 - str-Enum hybrid keeps statuses JSON-serializable as plain strings
    """Lifecycle status of a single plan step.

    `blocked` is only reachable when the capability runs with
    `enable_subtasks=True`; otherwise the toolset rejects it.
    """

    pending = "pending"
    in_progress = "in_progress"
    completed = "completed"
    cancelled = "cancelled"
    blocked = "blocked"


class PlanMeta(BaseModel):
    """Optional context shared by the entire plan."""

    goal: str = Field(default="", max_length=300)
    note: str = Field(default="", max_length=1500)


class PlanItem(BaseModel):
    """One step in the plan.

    Used both as the `write_plan` input and as the stored item. Omit `id` for
    new steps; include an existing ID to retain a step when restructuring.

    Attributes:
        id: Stable identifier assigned by the store.
        content: Imperative description of the step, e.g. `Add the database migration`.
        status: Current status of this step.
        active_form: Optional present-continuous label shown while the step runs,
            e.g. `Adding the database migration`.
        parent_id: Parent step id for subtask hierarchies (subtasks mode only).
        depends_on: Ids of steps that must complete before this one (subtasks mode only).
    """

    id: str = Field(
        default_factory=lambda: uuid4().hex[:8],
        description="Existing step ID when rewriting; omit for a new step.",
    )
    content: str = Field(
        description='Imperative description of the step, e.g. "Add the database migration".'
    )
    status: TaskStatus = Field(
        default=TaskStatus.pending,
        description='Current status of this step. "blocked" requires subtasks to be enabled.',
    )
    active_form: str = Field(
        default="",
        description='Present-continuous label shown while the step runs, e.g. "Adding the database migration".',
    )
    parent_id: str | None = Field(
        default=None,
        description="Parent step id for a subtask hierarchy. Requires subtasks to be enabled.",
    )
    depends_on: list[str] = Field(
        default_factory=lambda: [],
        description="IDs of prerequisites, or @ref names in write_plan. Requires subtasks to be enabled.",
    )
    note: str = Field(
        default="",
        max_length=600,
        description="Short task context or a pointer to details.",
    )
    ref: str | None = Field(
        default=None,
        exclude=True,
        max_length=64,
        pattern=r"^[A-Za-z][A-Za-z0-9_-]*$",
        description="Temporary name for this task within write_plan; reference it as @name in depends_on.",
    )
    subtasks: list[PlanItem] = Field(
        default_factory=list,
        exclude=True,
        description="Optional nested subtasks when writing a plan.",
    )


class PlanStatusUpdate(BaseModel):
    """One entry of the `update_task_statuses` batch tool."""

    task_id: str = Field(description="Id of the step to update (from `read_plan`).")
    status: TaskStatus = Field(
        description="New status: pending, in_progress, completed, or cancelled -- "
        "or blocked, when subtasks are enabled."
    )
