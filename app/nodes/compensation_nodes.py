"""
compensation_nodes — Saga rollback handlers.

Architectural decisions
-----------------------
* Each compensation node undoes **exactly one** side-effect produced by
  a forward node.  The naming convention is ``undo_<original_step>``.

* Compensation nodes are regular LangGraph nodes (``dict -> dict``).
  They are wired into the graph as an alternative path triggered when
  the workflow enters ``FAILED`` status.

* ``run_compensation`` is a **meta-node** that iterates the
  ``compensation_stack`` in LIFO order (reverse chronological) and
  dispatches to the correct undo handler.  If any compensation itself
  fails, the workflow moves to ``COMPENSATED`` with an error note —
  manual intervention is expected at that point.

* Compensation functions are intentionally **lenient**: they catch
  exceptions internally so that one failing undo does not block the
  rest of the stack.
"""

from __future__ import annotations

import time
from typing import Any

from app.nodes.save_node import get_store
from app.utils.logger import get_logger

logger = get_logger("nodes.compensation")

# ── Individual compensation handlers ────────────────────────────────────


def undo_save_result(state: dict[str, Any]) -> dict[str, Any]:
    """Remove the persisted record created by ``save_node``.

    Idempotent: silently succeeds if the record is already absent.
    """
    execution_id = state.get("execution_id", "unknown")
    store = get_store()

    start = time.monotonic()
    removed = store.pop(execution_id, None)
    duration_ms = round((time.monotonic() - start) * 1000, 2)

    logger.info(
        "compensation.undo_save_result",
        extra={
            "execution_id": execution_id,
            "step": "undo_save_result",
            "record_found": removed is not None,
            "duration_ms": duration_ms,
        },
    )
    return {}


def undo_process_result(state: dict[str, Any]) -> dict[str, Any]:
    """Clear the processing result from state.

    This is a logical undo — in a real system it may also revoke
    downstream API calls or cancel pending tasks.
    """
    execution_id = state.get("execution_id", "unknown")

    logger.info(
        "compensation.undo_process_result",
        extra={
            "execution_id": execution_id,
            "step": "undo_process_result",
        },
    )
    return {"result": None}


# ── Registry of compensation actions ────────────────────────────────────

_COMPENSATION_REGISTRY: dict[str, Any] = {
    "undo_save_result": undo_save_result,
    "undo_process_result": undo_process_result,
}


# ── Meta-node: saga orchestrator ────────────────────────────────────────


def run_compensation(state: dict[str, Any]) -> dict[str, Any]:
    """Execute all pending compensations in reverse order (LIFO).

    This node is invoked by the graph when transitioning from ``FAILED``
    into the compensation sub-graph.

    Returns
    -------
    dict
        Partial state update with ``status`` set to ``COMPENSATED`` on
        success, or ``COMPENSATED`` with an error note if any handler
        itself failed.
    """
    execution_id = state.get("execution_id", "unknown")
    stack: list[str] = list(state.get("compensation_stack", []))

    logger.info(
        "compensation.start",
        extra={
            "execution_id": execution_id,
            "step": "run_compensation",
            "stack": stack,
        },
    )

    errors: list[str] = []

    # LIFO — most recent side-effect is undone first.
    for action_name in reversed(stack):
        handler = _COMPENSATION_REGISTRY.get(action_name)
        if handler is None:
            msg = f"No compensation handler registered for '{action_name}'"
            logger.error(
                "compensation.missing_handler",
                extra={"execution_id": execution_id, "action": action_name},
            )
            errors.append(msg)
            continue

        try:
            handler(state)
            logger.info(
                "compensation.action_done",
                extra={
                    "execution_id": execution_id,
                    "action": action_name,
                    "status": "success",
                },
            )
        except Exception as exc:
            msg = f"Compensation '{action_name}' failed: {exc}"
            logger.error(
                "compensation.action_failed",
                extra={
                    "execution_id": execution_id,
                    "action": action_name,
                    "error": str(exc),
                },
            )
            errors.append(msg)

    # Clear the stack regardless — we've attempted everything.
    # Return full merged state so no keys are lost.
    merged: dict[str, Any] = dict(state)
    merged["compensation_stack"] = []
    merged["status"] = "COMPENSATED"

    if errors:
        merged["error_message"] = (
            state.get("error_message", "")
            + " | Compensation errors: "
            + "; ".join(errors)
        )

    logger.info(
        "compensation.done",
        extra={
            "execution_id": execution_id,
            "step": "run_compensation",
            "errors": len(errors),
        },
    )

    return merged
