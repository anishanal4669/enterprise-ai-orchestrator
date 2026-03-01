"""
workflow_graph — LangGraph state-machine definition.

Architectural decisions
-----------------------
* The graph is a **StateGraph** operating on plain ``dict`` state so that
  it stays compatible with LangGraph's built-in checkpointing and
  serialisation.  The ``AgentState`` Pydantic model is used only at the
  boundary (input validation / final output) — inside the graph every
  node receives a raw dict.

* **All transitions are explicit.**  There are zero autonomous "agent
  loops" or LLM-decided routing.  Branching is handled by deterministic
  conditional edges that inspect ``state["status"]`` or
  ``state["classification"]``.

* The **saga compensation sub-graph** is reachable from any node's output
  via the ``_route_after_*`` functions.  When ``status == "FAILED"`` the
  graph routes to ``run_compensation`` instead of the next happy-path
  node.

* The graph is compiled once via ``build_workflow()`` and reused across
  invocations — construction cost is paid only at import / startup time.

Flow
----
::

    START
      → classify_input
      → process_request
      → save_result
      → send_notification
      → END

    Any step FAILED → run_compensation → END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.nodes.classify_node import classify_node
from app.nodes.compensation_nodes import run_compensation
from app.nodes.notify_node import notify_node
from app.nodes.process_node import process_node
from app.nodes.save_node import save_node
from app.utils.logger import get_logger

logger = get_logger("graph.workflow")


# ── Conditional routing functions ───────────────────────────────────────


def _route_after_classify(state: dict[str, Any]) -> str:
    """Route after classification: continue or compensate."""
    if state.get("status") == "FAILED":
        return "run_compensation"
    return "process_request"


def _route_after_process(state: dict[str, Any]) -> str:
    """Route after processing: continue or compensate."""
    if state.get("status") == "FAILED":
        return "run_compensation"
    return "save_result"


def _route_after_save(state: dict[str, Any]) -> str:
    """Route after save: continue or compensate."""
    if state.get("status") == "FAILED":
        return "run_compensation"
    return "send_notification"


def _route_after_notify(state: dict[str, Any]) -> str:
    """Route after notification: complete or compensate."""
    if state.get("status") == "FAILED":
        return "run_compensation"
    return END


# ── Graph construction ──────────────────────────────────────────────────


def build_workflow() -> Any:
    """Construct and compile the deterministic workflow graph.

    Returns
    -------
    CompiledGraph
        A LangGraph compiled graph ready to be invoked with a state dict.

    Notes
    -----
    The returned object supports:
    * ``graph.invoke(state_dict)`` — synchronous single-shot execution
    * ``graph.stream(state_dict)`` — step-by-step streaming
    """

    graph = StateGraph(dict)

    # ── Register nodes ──────────────────────────────────────────────
    graph.add_node("classify_input", classify_node)
    graph.add_node("process_request", process_node)
    graph.add_node("save_result", save_node)
    graph.add_node("send_notification", notify_node)
    graph.add_node("run_compensation", run_compensation)

    # ── Edges ───────────────────────────────────────────────────────
    # Entry point
    graph.add_edge(START, "classify_input")

    # Happy path with failure guards
    graph.add_conditional_edges(
        "classify_input",
        _route_after_classify,
        {
            "process_request": "process_request",
            "run_compensation": "run_compensation",
        },
    )

    graph.add_conditional_edges(
        "process_request",
        _route_after_process,
        {
            "save_result": "save_result",
            "run_compensation": "run_compensation",
        },
    )

    graph.add_conditional_edges(
        "save_result",
        _route_after_save,
        {
            "send_notification": "send_notification",
            "run_compensation": "run_compensation",
        },
    )

    graph.add_conditional_edges(
        "send_notification",
        _route_after_notify,
        {
            END: END,
            "run_compensation": "run_compensation",
        },
    )

    # Compensation always terminates the workflow
    graph.add_edge("run_compensation", END)

    # ── Compile ─────────────────────────────────────────────────────
    compiled = graph.compile()

    logger.info("workflow_graph.compiled", extra={"step": "build_workflow"})
    return compiled
