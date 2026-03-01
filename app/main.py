"""
main — Entry point for the enterprise AI workflow orchestrator.

Usage
-----
::

    # Run with default examples
    python -m app.main

    # Run with custom input
    python -m app.main "I want to transfer $500 to my savings account"

Architectural decisions
-----------------------
* ``run_workflow()`` is the single public API.  It:
  1. Validates input via the ``AgentState`` Pydantic model.
  2. Converts to a plain dict for LangGraph.
  3. Invokes the compiled graph.
  4. Re-validates the output back into ``AgentState``.

* Three example inputs are executed by default to demonstrate the
  deterministic branching across classification labels.

* All logging is structured JSON (see ``app.utils.logger``) so output
  can be piped into ``jq`` or indexed by a log aggregator.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from app.graph.workflow_graph import build_workflow
from app.state.agent_state import AgentState, WorkflowStatus
from app.utils.logger import configure_logging, get_logger

logger = get_logger("main")


def run_workflow(input_text: str) -> AgentState:
    """Execute the deterministic workflow end-to-end.

    Parameters
    ----------
    input_text:
        The raw user/system input that the workflow processes.

    Returns
    -------
    AgentState
        The fully resolved state after the graph terminates.
    """
    # ── 1. Bootstrap state ──────────────────────────────────────────
    initial_state = AgentState(input_text=input_text)
    execution_id = initial_state.execution_id

    logger.info(
        "workflow.start",
        extra={
            "execution_id": execution_id,
            "step": "main",
            "status": "PENDING",
        },
    )

    # ── 2. Build graph (cheap — cached internally by LangGraph) ─────
    graph = build_workflow()

    # ── 3. Invoke ───────────────────────────────────────────────────
    start = time.monotonic()
    state_dict: dict[str, Any] = graph.invoke(
        initial_state.to_langraph_dict()
    )
    duration_ms = round((time.monotonic() - start) * 1000, 2)

    # ── 4. Deserialise & validate output ────────────────────────────
    final_state = AgentState.from_langraph_dict(state_dict)

    logger.info(
        "workflow.end",
        extra={
            "execution_id": execution_id,
            "step": "main",
            "status": final_state.status.value,
            "duration_ms": duration_ms,
        },
    )

    return final_state


def _print_result(state: AgentState) -> None:
    """Pretty-print the workflow outcome."""
    print("\n" + "=" * 72)
    print(f"  Execution ID  : {state.execution_id}")
    print(f"  Input         : {state.input_text[:80]}")
    print(f"  Classification: {state.classification}")
    print(f"  Status        : {state.status.value}")
    if state.result:
        print(f"  Result        : {json.dumps(state.result, indent=2)}")
    if state.error_message:
        print(f"  Error         : {state.error_message}")
    print(f"  Steps Done    : {sorted(state.completed_steps)}")
    print("=" * 72 + "\n")


# ── CLI entry point ─────────────────────────────────────────────────────

EXAMPLE_INPUTS: list[str] = [
    "I have a complaint about my recent order — it arrived broken and I am very frustrated.",
    "I would like to transfer $2,500 from my checking account to savings.",
    "What are the interest rates for a 30-year fixed mortgage?",
    "xyzzy foobar baz",  # → "unknown" classification
]


def main() -> None:
    """Run one or more workflow executions."""
    configure_logging()

    inputs = sys.argv[1:] if len(sys.argv) > 1 else EXAMPLE_INPUTS

    print("\n🔷  Enterprise AI Orchestrator — Deterministic Workflow Engine")
    print(f"    Running {len(inputs)} workflow(s)…\n")

    for text in inputs:
        try:
            result = run_workflow(text)
            _print_result(result)
        except Exception as exc:
            logger.error(
                "workflow.unhandled_exception",
                extra={"error": str(exc), "step": "main"},
            )
            print(f"  ❌  Unhandled error: {exc}\n")


if __name__ == "__main__":
    main()
