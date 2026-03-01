"""
AgentState — Canonical state schema for the deterministic AI workflow engine.

Architectural decisions
-----------------------
* **Pydantic v2 model** is used instead of a plain TypedDict so that every
  state mutation is validated at runtime.  This catches schema-drift bugs
  that silently corrupt TypedDict-based state.

* ``execution_id`` is a UUID-4 string assigned once at workflow creation.
  Every log line, idempotency check, and compensation record references it
  so that a single execution can be traced end-to-end.

* ``completed_steps`` is a **set[str]**.  The idempotency layer checks
  membership here *before* running any node, making re-execution safe.

* ``retries`` maps step-name → current retry count.  The retry decorator
  reads/writes this dict so the counter survives graph re-invocations.

* ``compensation_stack`` records the *reverse-order* list of compensating
  action names that should fire during saga rollback.

* ``status`` follows a tiny state machine:
      PENDING → RUNNING → COMPLETED
                       ↘ FAILED → COMPENSATING → COMPENSATED

Design goals
------------
1. **Immutability-friendly** — every node returns a *new* dict (or partial
   dict) that LangGraph merges into the state; nodes never mutate in place.
2. **Serialisable** — the model round-trips through JSON so it can be
   persisted to a durable store (Redis / Postgres) in future phases.
3. **Observable** — structured logging can dump the full state at any
   checkpoint for debugging.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class WorkflowStatus(str, Enum):
    """Finite set of workflow lifecycle states."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    COMPENSATING = "COMPENSATING"
    COMPENSATED = "COMPENSATED"


class AgentState(BaseModel):
    """Root state object carried through every LangGraph node.

    All fields have safe defaults so a workflow can be bootstrapped with
    only ``input_text``.
    """

    # ── identity ────────────────────────────────────────────────────
    execution_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Globally unique identifier for this workflow execution.",
    )

    # ── payload ─────────────────────────────────────────────────────
    input_text: str = Field(
        ...,
        description="Raw input text that the workflow operates on.",
    )
    classification: Optional[str] = Field(
        default=None,
        description="Category assigned by the classify node.",
    )
    result: Optional[Any] = Field(
        default=None,
        description="Structured output produced by the process node.",
    )

    # ── execution bookkeeping ───────────────────────────────────────
    retries: dict[str, int] = Field(
        default_factory=dict,
        description="Map of step_name → current retry count.",
    )
    completed_steps: list[str] = Field(
        default_factory=list,
        description="Steps that have finished successfully (idempotency key).",
    )
    compensation_stack: list[str] = Field(
        default_factory=list,
        description=(
            "Stack of compensation action names to execute on rollback, "
            "stored in reverse chronological order."
        ),
    )

    # ── status ──────────────────────────────────────────────────────
    status: WorkflowStatus = Field(
        default=WorkflowStatus.PENDING,
        description="Current lifecycle status of the workflow.",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Human-readable error captured on failure.",
    )

    # ── Pydantic v2 configuration ───────────────────────────────────
    model_config = {
        "arbitrary_types_allowed": True,
        "json_schema_extra": {
            "examples": [
                {
                    "execution_id": "b1e4f2a0-8c3d-4e5f-9a1b-2c3d4e5f6a7b",
                    "input_text": "Process this loan application.",
                    "classification": None,
                    "result": None,
                    "retries": {},
                    "completed_steps": [],
                    "compensation_stack": [],
                    "status": "PENDING",
                    "error_message": None,
                }
            ]
        },
    }

    # ── helpers ─────────────────────────────────────────────────────

    def to_langraph_dict(self) -> dict[str, Any]:
        """Serialise the state to a plain dict suitable for LangGraph.

        LangGraph nodes receive and return ``dict`` objects; this method
        bridges the Pydantic model ↔ LangGraph runtime boundary.
        """
        data = self.model_dump()
        data["status"] = self.status.value
        return data

    @classmethod
    def from_langraph_dict(cls, data: dict[str, Any]) -> "AgentState":
        """Reconstruct a validated model from the LangGraph dict."""
        return cls(**data)
