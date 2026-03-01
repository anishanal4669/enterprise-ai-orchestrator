"""
classify_node — Deterministic classification step.

Architectural decisions
-----------------------
* This node categorises the incoming ``input_text`` into one of a fixed
  set of labels (``inquiry``, ``complaint``, ``transaction``, ``unknown``).

* In production the classification would call an LLM or a fine-tuned
  classifier behind an OpenAI-compatible endpoint.  The current
  implementation uses a **mock rule-based classifier** so the project
  can run without API keys during development and testing.

* The mock is toggled by a simple flag; swapping in a real LLM call
  requires changing only the ``_classify_text()`` helper.

* The ``@idempotent`` / ``@with_retry`` decorators are stacked in the
  correct order: idempotency check runs first (outermost), retries wrap
  only the inner business logic.
"""

from __future__ import annotations

import time
from typing import Any

from app.utils.idempotency import idempotent
from app.utils.logger import get_logger
from app.utils.retry import with_retry

logger = get_logger("nodes.classify")

# ── Business logic (pure function) ──────────────────────────────────────

CLASSIFICATION_RULES: dict[str, list[str]] = {
    "complaint": ["complaint", "issue", "problem", "broken", "unhappy", "frustrated"],
    "transaction": ["transfer", "payment", "deposit", "withdraw", "balance", "account"],
    "inquiry": ["question", "how", "what", "when", "where", "help", "info"],
}


def _classify_text(text: str) -> str:
    """Rule-based mock classifier.

    Replace this function with an LLM call for production use.
    The signature ``(str) -> str`` stays the same so the node wrapper
    needs no changes.
    """
    lower = text.lower()
    for label, keywords in CLASSIFICATION_RULES.items():
        if any(kw in lower for kw in keywords):
            return label
    return "unknown"


# ── LangGraph node ──────────────────────────────────────────────────────

@idempotent("classify_input")
@with_retry("classify_input", max_retries=3)
def classify_node(state: dict[str, Any]) -> dict[str, Any]:
    """Classify the input text and write the label into state.

    Returns
    -------
    dict
        Partial state update with ``classification`` and ``status``.
    """
    execution_id = state.get("execution_id", "unknown")
    input_text: str = state["input_text"]

    start = time.monotonic()
    classification = _classify_text(input_text)
    duration_ms = round((time.monotonic() - start) * 1000, 2)

    logger.info(
        "classify.done",
        extra={
            "execution_id": execution_id,
            "step": "classify_input",
            "classification": classification,
            "duration_ms": duration_ms,
        },
    )

    return {
        "classification": classification,
        "status": "RUNNING",
    }
