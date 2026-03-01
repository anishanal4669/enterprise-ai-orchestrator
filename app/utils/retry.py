"""
retry — Deterministic retry decorator for workflow nodes.

Architectural decisions
-----------------------
* **Exponential back-off** with a configurable base and cap prevents
  thunder-herd effects when an external service recovers.

* The retry counter lives **inside AgentState.retries[step_name]** so it
  survives across graph re-invocations and can be inspected by operators.

* On final failure the decorator marks ``state.status = FAILED`` and
  records the exception in ``state.error_message``.  The graph's
  conditional edges can then route to the compensation sub-graph.

* The decorator is *transparent* — it wraps any ``(dict) -> dict`` node
  function without altering its signature, so LangGraph never knows the
  difference.

* **No global mutable state**: all counters are read/written through the
  state dict passed into each invocation.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Callable

logger = logging.getLogger("enterprise_ai_orchestrator.retry")


def with_retry(
    step_name: str,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    backoff_cap: float = 30.0,
) -> Callable:
    """Decorate a LangGraph node function with deterministic retry logic.

    Parameters
    ----------
    step_name:
        Logical name of the workflow step — used as key into
        ``state["retries"]``.
    max_retries:
        Maximum number of retry attempts *after* the initial try
        (total attempts = max_retries + 1).
    backoff_base:
        Base seconds for exponential back-off (``base * 2^attempt``).
    backoff_cap:
        Upper bound on any single sleep duration.

    Returns
    -------
    Callable
        A decorator that wraps a ``(state: dict) -> dict`` node function.

    Usage
    -----
    ::

        @with_retry("classify_input", max_retries=3)
        def classify_node(state: dict) -> dict:
            ...
    """

    def decorator(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable:
        @functools.wraps(fn)
        def wrapper(state: dict[str, Any]) -> dict[str, Any]:
            execution_id = state.get("execution_id", "unknown")
            retries: dict[str, int] = dict(state.get("retries", {}))
            current_attempt = retries.get(step_name, 0)

            while current_attempt <= max_retries:
                try:
                    logger.info(
                        "retry.attempt",
                        extra={
                            "execution_id": execution_id,
                            "step": step_name,
                            "attempt": current_attempt,
                            "max_retries": max_retries,
                        },
                    )

                    # Execute the actual node logic
                    result = fn(state)

                    # Success — reset retry counter and return.
                    # Return only the partial update here; the idempotency
                    # wrapper (outer layer) merges it into the full state.
                    retries[step_name] = 0
                    result["retries"] = retries
                    return result

                except Exception as exc:
                    current_attempt += 1
                    retries[step_name] = current_attempt

                    if current_attempt > max_retries:
                        logger.error(
                            "retry.exhausted",
                            extra={
                                "execution_id": execution_id,
                                "step": step_name,
                                "attempts": current_attempt,
                                "error": str(exc),
                            },
                        )
                        # Return partial update — the idempotency wrapper
                        # will merge it into the full state.
                        return {
                            "retries": retries,
                            "status": "FAILED",
                            "error_message": (
                                f"Step '{step_name}' failed after "
                                f"{max_retries} retries: {exc}"
                            ),
                        }

                    sleep_seconds = min(
                        backoff_base * (2 ** (current_attempt - 1)),
                        backoff_cap,
                    )
                    logger.warning(
                        "retry.backoff",
                        extra={
                            "execution_id": execution_id,
                            "step": step_name,
                            "attempt": current_attempt,
                            "sleep_seconds": sleep_seconds,
                            "error": str(exc),
                        },
                    )
                    time.sleep(sleep_seconds)

                    # Update state so the counter is visible to the next
                    # attempt even within the same invocation.
                    state = {**state, "retries": retries}

            # Defensive — should never be reached
            return {
                "retries": retries,
                "status": "FAILED",
                "error_message": f"Step '{step_name}' exhausted retries.",
            }

        return wrapper

    return decorator
