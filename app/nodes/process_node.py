"""
process_node — Core business-logic processing step.

Architectural decisions
-----------------------
* Processing differs by classification label.  A strategy dict maps each
  label to a pure handler function, keeping the node dispatcher thin.

* Each handler returns a structured ``dict`` (the "result") rather than
  free-form text.  Down-stream nodes can rely on a predictable schema.

* In production the handlers would call LLMs, databases, or external
  APIs.  The current implementations are **mock stubs** that simulate
  latency and return canned data.

* A compensation action (``undo_process_result``) is registered via the
  ``@idempotent`` decorator so the saga layer can roll back if a later
  step fails.
"""

from __future__ import annotations

import time
from typing import Any

from app.utils.idempotency import idempotent
from app.utils.logger import get_logger
from app.utils.retry import with_retry

logger = get_logger("nodes.process")

# ── Strategy handlers (pure functions) ──────────────────────────────────


def _handle_complaint(text: str) -> dict[str, Any]:
    """Mock complaint-resolution pipeline."""
    return {
        "action": "escalate_to_support",
        "priority": "high",
        "summary": f"Complaint received: {text[:120]}",
        "suggested_response": (
            "We sincerely apologise for the inconvenience. "
            "A support agent will contact you within 2 hours."
        ),
    }


def _handle_transaction(text: str) -> dict[str, Any]:
    """Mock transaction-processing pipeline."""
    return {
        "action": "process_transaction",
        "priority": "medium",
        "summary": f"Transaction request: {text[:120]}",
        "transaction_id": "TXN-MOCK-001",
        "status": "processed",
    }


def _handle_inquiry(text: str) -> dict[str, Any]:
    """Mock knowledge-base lookup."""
    return {
        "action": "provide_information",
        "priority": "low",
        "summary": f"Inquiry received: {text[:120]}",
        "response": (
            "Based on our records, here is the information you requested. "
            "Please visit our FAQ for more details."
        ),
    }


def _handle_unknown(text: str) -> dict[str, Any]:
    """Fallback for unclassifiable inputs."""
    return {
        "action": "manual_review",
        "priority": "medium",
        "summary": f"Unclassified input: {text[:120]}",
        "response": (
            "We could not automatically categorise your request. "
            "It has been forwarded to a human reviewer."
        ),
    }


_STRATEGY: dict[str, Any] = {
    "complaint": _handle_complaint,
    "transaction": _handle_transaction,
    "inquiry": _handle_inquiry,
    "unknown": _handle_unknown,
}


# ── LangGraph node ──────────────────────────────────────────────────────


@idempotent("process_request", compensation_action="undo_process_result")
@with_retry("process_request", max_retries=3)
def process_node(state: dict[str, Any]) -> dict[str, Any]:
    """Execute classification-aware processing and store the result.

    Returns
    -------
    dict
        Partial state update with ``result`` and ``status``.
    """
    execution_id = state.get("execution_id", "unknown")
    classification: str = state.get("classification", "unknown")
    input_text: str = state["input_text"]

    handler = _STRATEGY.get(classification, _handle_unknown)

    start = time.monotonic()
    result = handler(input_text)
    duration_ms = round((time.monotonic() - start) * 1000, 2)

    logger.info(
        "process.done",
        extra={
            "execution_id": execution_id,
            "step": "process_request",
            "classification": classification,
            "duration_ms": duration_ms,
        },
    )

    return {
        "result": result,
        "status": "RUNNING",
    }
