"""
logger — Structured logging configuration for the workflow engine.

Architectural decisions
-----------------------
* **JSON-structured output** is produced by a custom ``logging.Formatter``
  so that log lines are machine-parseable (ready for ELK / Datadog / Loki).

* Every log record carries ``execution_id``, ``step``, ``timestamp`` as
  first-class fields — this mirrors the context that OpenTelemetry span
  attributes would carry, making a future OTel migration trivial.

* The module exposes a single ``get_logger(name)`` factory so every module
  in the project gets the same handler/formatter without duplicating setup.

* ``configure_logging()`` is idempotent — safe to call from tests,
  ``main.py``, or notebooks without doubling handlers.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class StructuredFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects.

    Fields
    ------
    * ``timestamp`` — ISO-8601 UTC
    * ``level`` — WARNING / INFO / ERROR / …
    * ``logger`` — logger name
    * ``message`` — the log message
    * any ``extra`` kwargs passed by the caller
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Merge caller-supplied extras (e.g. execution_id, step, …)
        for key in (
            "execution_id",
            "step",
            "attempt",
            "max_retries",
            "sleep_seconds",
            "error",
            "reason",
            "compensation_action",
            "status",
            "duration_ms",
            "classification",
        ):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Set up the root ``enterprise_ai_orchestrator`` logger hierarchy.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    root_logger = logging.getLogger("enterprise_ai_orchestrator")
    root_logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(handler)

    # Prevent propagation to the default root logger which would
    # produce duplicate, unstructured lines.
    root_logger.propagate = False

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``enterprise_ai_orchestrator`` namespace.

    Parameters
    ----------
    name:
        Dotted suffix, e.g. ``"nodes.classify"`` → logger name becomes
        ``"enterprise_ai_orchestrator.nodes.classify"``.
    """
    configure_logging()
    return logging.getLogger(f"enterprise_ai_orchestrator.{name}")
