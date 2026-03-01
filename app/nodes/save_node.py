"""
save_node — Persist the processing result to a durable store.

Architectural decisions
-----------------------
* In production this node writes to a database (Postgres / DynamoDB).
  The current implementation uses an **in-memory dict** acting as a
  mock store so the project is self-contained.

* A compensation action (``undo_save_result``) is registered so that
  on saga rollback the persisted record can be logically deleted.

* The save is guarded by ``@idempotent`` — if the workflow is replayed
  after a crash the record will not be duplicated.
"""

from __future__ import annotations

import time
from typing import Any

from app.utils.idempotency import idempotent
from app.utils.logger import get_logger
from app.utils.retry import with_retry

logger = get_logger("nodes.save")

# ── Mock persistence layer ──────────────────────────────────────────────

_STORE: dict[str, Any] = {}


def get_store() -> dict[str, Any]:
    """Expose the in-memory store for testing and compensation."""
    return _STORE


# ── LangGraph node ──────────────────────────────────────────────────────


@idempotent("save_result", compensation_action="undo_save_result")
@with_retry("save_result", max_retries=3)
def save_node(state: dict[str, Any]) -> dict[str, Any]:
    """Persist the ``result`` to the mock store keyed by ``execution_id``.

    Returns
    -------
    dict
        Partial state update (status only — the result is already in state).
    """
    execution_id = state.get("execution_id", "unknown")
    result = state.get("result")

    start = time.monotonic()

    record = {
        "execution_id": execution_id,
        "classification": state.get("classification"),
        "result": result,
        "saved_at": time.time(),
    }
    _STORE[execution_id] = record

    duration_ms = round((time.monotonic() - start) * 1000, 2)

    logger.info(
        "save.done",
        extra={
            "execution_id": execution_id,
            "step": "save_result",
            "duration_ms": duration_ms,
        },
    )

    return {
        "status": "RUNNING",
    }
