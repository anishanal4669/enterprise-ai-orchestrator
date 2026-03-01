"""
notify_node — Send notification after successful processing.

Architectural decisions
-----------------------
* This is the **last happy-path step** in the workflow.  If it fails,
  the saga compensation sub-graph fires (see ``compensation_nodes.py``).

* In production the node would call an email / SMS / webhook service.
  The mock implementation logs the notification payload.

* No compensation action is registered for the notification itself —
  once sent, a notification cannot be "unsent".  The saga only compensates
  *prior* durable side-effects (e.g. the saved record).
"""

from __future__ import annotations

import time
from typing import Any

from app.utils.idempotency import idempotent
from app.utils.logger import get_logger
from app.utils.retry import with_retry

logger = get_logger("nodes.notify")


# ── Mock notification sender ────────────────────────────────────────────


def _send_notification(execution_id: str, result: Any) -> dict[str, Any]:
    """Simulate sending a notification.

    Replace with real email / Slack / webhook integration in production.
    """
    return {
        "channel": "email",
        "recipient": "ops-team@example.com",
        "subject": f"Workflow {execution_id} completed",
        "body_preview": str(result)[:200],
        "sent": True,
    }


# ── LangGraph node ──────────────────────────────────────────────────────


@idempotent("send_notification")
@with_retry("send_notification", max_retries=3)
def notify_node(state: dict[str, Any]) -> dict[str, Any]:
    """Send a notification summarising the workflow outcome.

    Returns
    -------
    dict
        Partial state update — marks workflow ``COMPLETED`` on success.
    """
    execution_id = state.get("execution_id", "unknown")
    result = state.get("result")

    start = time.monotonic()
    notification = _send_notification(execution_id, result)
    duration_ms = round((time.monotonic() - start) * 1000, 2)

    logger.info(
        "notify.done",
        extra={
            "execution_id": execution_id,
            "step": "send_notification",
            "duration_ms": duration_ms,
            "status": "sent",
        },
    )

    return {
        "status": "COMPLETED",
    }
