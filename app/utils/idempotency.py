"""
idempotency — Guard that prevents duplicate execution of workflow steps.

Architectural decisions
-----------------------
* **Check-before-execute** pattern: every node call is wrapped so that
  the function body is *skipped entirely* when ``step_name`` is already
  in ``state["completed_steps"]``.  This makes re-execution of the
  entire graph safe (e.g. after a process restart or retry).

* The guard operates purely on the in-memory state dict — no external
  store is required.  A future phase can layer a durable idempotency
  store (Redis / Postgres) by shadowing this module.

* On successful execution the decorator appends the step to
  ``completed_steps`` **and** pushes an optional compensation action
  onto ``compensation_stack`` so the saga layer knows what to undo.

* The decorator is composable with ``@with_retry`` — apply
  ``@idempotent`` *outside* ``@with_retry`` so the idempotency check
  happens first and retries are scoped to a single non-duplicated call.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional

logger = logging.getLogger("enterprise_ai_orchestrator.idempotency")


def idempotent(
    step_name: str,
    compensation_action: Optional[str] = None,
) -> Callable:
    """Decorate a node function with idempotency and compensation tracking.

    Parameters
    ----------
    step_name:
        Logical name used as the idempotency key inside
        ``state["completed_steps"]``.
    compensation_action:
        Optional name of the compensating node to push onto
        ``state["compensation_stack"]`` after successful execution.
        Pass ``None`` if the step needs no rollback.

    Returns
    -------
    Callable
        A decorator wrapping a ``(state: dict) -> dict`` node function.

    Usage
    -----
    ::

        @idempotent("classify_input")
        @with_retry("classify_input", max_retries=3)
        def classify_node(state: dict) -> dict:
            ...
    """

    def decorator(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable:
        @functools.wraps(fn)
        def wrapper(state: dict[str, Any]) -> dict[str, Any]:
            execution_id = state.get("execution_id", "unknown")
            completed: list[str] = list(state.get("completed_steps", []))

            # ── Idempotency guard ───────────────────────────────────
            if step_name in completed:
                logger.info(
                    "idempotency.skipped",
                    extra={
                        "execution_id": execution_id,
                        "step": step_name,
                        "reason": "already_completed",
                    },
                )
                # Return full state unchanged so no keys are lost.
                return dict(state)

            # ── Execute the wrapped node ────────────────────────────
            result = fn(state)

            # Merge result into full state so downstream nodes see
            # every key (LangGraph replaces state with what we return).
            merged: dict[str, Any] = {**state, **result}

            # ── Mark completed ──────────────────────────────────────
            if step_name not in completed:
                completed.append(step_name)
            merged["completed_steps"] = completed

            # ── Register compensation action on the saga stack ──────
            if compensation_action is not None:
                comp_stack: list[str] = list(
                    merged.get("compensation_stack", [])
                )
                if compensation_action not in comp_stack:
                    comp_stack.append(compensation_action)
                merged["compensation_stack"] = comp_stack

            logger.info(
                "idempotency.completed",
                extra={
                    "execution_id": execution_id,
                    "step": step_name,
                    "compensation_action": compensation_action,
                },
            )
            return merged

        return wrapper

    return decorator
