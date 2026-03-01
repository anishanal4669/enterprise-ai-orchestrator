# Enterprise AI Orchestrator

A **production-grade deterministic AI workflow engine** built with Python and [LangGraph](https://github.com/langchain-ai/langgraph). It converts probabilistic LLM agent behaviour into a repeatable, observable state machine — think Temporal / Airflow semantics applied to AI agents.

---

## Why This Exists

Most LLM-based agents operate as open-ended reasoning loops. That's powerful for exploration but dangerous in production systems where you need:

- **Deterministic execution** — the same input always follows the same path.
- **Safe retries** — a crash mid-workflow can be recovered without duplicating side-effects.
- **Saga rollback** — if step 4 fails, steps 1-3 can be compensated in reverse order.
- **Auditability** — every step emits structured JSON logs traceable by a single `execution_id`.

This project delivers all four in a clean, modular codebase.

---

## Architecture

```
START
  → classify_input       (rule-based / LLM classifier)
  → process_request      (strategy pattern per classification)
  → save_result          (persist to store)
  → send_notification    (email / webhook)
  → END

  Any step FAILED → run_compensation (LIFO saga rollback) → END
```

All transitions are **explicit conditional edges** in LangGraph — zero autonomous agent loops.

---

## Project Structure

```
enterprise-ai-orchestrator/
│
├── app/
│   ├── state/
│   │   └── agent_state.py           # Pydantic v2 state schema + WorkflowStatus enum
│   │
│   ├── nodes/
│   │   ├── classify_node.py         # Input classification (mock rule-based; swap for LLM)
│   │   ├── process_node.py          # Strategy-pattern processor per classification
│   │   ├── save_node.py             # Persist result to a durable store (mock in-memory)
│   │   ├── notify_node.py           # Send notification (mock; swap for email/Slack/webhook)
│   │   └── compensation_nodes.py    # Saga rollback handlers + LIFO meta-orchestrator
│   │
│   ├── graph/
│   │   └── workflow_graph.py        # LangGraph StateGraph definition with conditional edges
│   │
│   ├── utils/
│   │   ├── retry.py                 # Exponential-backoff retry decorator
│   │   ├── idempotency.py           # Check-before-execute idempotency guard
│   │   └── logger.py                # JSON structured logging (OpenTelemetry-ready)
│   │
│   └── main.py                      # CLI entry point + run_workflow() public API
│
└── requirements.txt
```

---

## Tech Stack

| Component | Choice |
|---|---|
| Language | Python 3.11+ |
| Workflow engine | LangGraph `StateGraph` |
| State validation | Pydantic v2 |
| LLM interface | OpenAI-compatible (mock stubs included) |
| Observability | JSON structured logging via `logging` module |

---

## Quick Start

```bash
# Clone & enter the project
cd enterprise-ai-orchestrator

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run with built-in examples (complaint, transaction, inquiry, unknown)
python -m app.main

# Run with custom input
python -m app.main "I want to transfer $500 to my savings account"
```

### Sample Output

```
🔷  Enterprise AI Orchestrator — Deterministic Workflow Engine
    Running 4 workflow(s)…

========================================================================
  Execution ID  : 695115d7-bce8-4935-b3ef-a24cbab1c8ac
  Input         : I have a complaint about my recent order — it arrived broken…
  Classification: complaint
  Status        : COMPLETED
  Result        : {
    "action": "escalate_to_support",
    "priority": "high",
    "summary": "Complaint received: …",
    "suggested_response": "We sincerely apologise…"
  }
  Steps Done    : ['classify_input', 'process_request', 'save_result', 'send_notification']
========================================================================
```

---

## Design Patterns

### 1. Deterministic State Machine

Every workflow step is a LangGraph node. Transitions are explicit conditional edges that inspect `state["status"]` — no LLM decides where to go next.

### 2. Retry with Exponential Backoff

The `@with_retry` decorator wraps any node function:

- Counter stored in `state["retries"][step_name]` (survives re-invocation).
- Configurable `max_retries`, `backoff_base`, `backoff_cap`.
- On exhaustion: sets `status = "FAILED"` and records the error.

### 3. Idempotent Execution

The `@idempotent` decorator checks `state["completed_steps"]` before running:

- If the step already completed → skip safely, return unchanged state.
- If not → execute, append to `completed_steps`, register compensation action.

This makes full-graph replay safe after any crash.

### 4. Saga Compensation (Rollback)

When any step fails, the graph routes to `run_compensation` which:

1. Reads the `compensation_stack` (populated by `@idempotent`).
2. Executes undo handlers in **LIFO** order (most recent first).
3. Sets `status = "COMPENSATED"`.

Currently registered compensations:

| Forward Step | Compensation |
|---|---|
| `process_request` | `undo_process_result` — clears the result |
| `save_result` | `undo_save_result` — deletes the persisted record |

### 5. Structured Observability

Every node emits JSON log lines with:

```json
{
  "timestamp": "2026-03-01T06:59:42.633Z",
  "level": "INFO",
  "logger": "enterprise_ai_orchestrator.nodes.classify",
  "message": "classify.done",
  "execution_id": "695115d7-…",
  "step": "classify_input",
  "classification": "complaint",
  "duration_ms": 0.01
}
```

Fields are chosen to map directly to OpenTelemetry span attributes for a future OTel integration.

---

## State Schema

| Field | Type | Description |
|---|---|---|
| `execution_id` | `str` (UUID-4) | Unique identifier for the workflow run |
| `input_text` | `str` | Raw input to process |
| `classification` | `str \| None` | Label assigned by the classify node |
| `result` | `Any \| None` | Structured output from the process node |
| `retries` | `dict[str, int]` | Step name → retry count |
| `completed_steps` | `list[str]` | Steps that finished (idempotency key) |
| `compensation_stack` | `list[str]` | Undo actions to fire on rollback (LIFO) |
| `status` | `WorkflowStatus` | `PENDING → RUNNING → COMPLETED \| FAILED → COMPENSATING → COMPENSATED` |
| `error_message` | `str \| None` | Human-readable error on failure |

---

## Extending the Engine

### Swap the mock classifier for a real LLM

Edit `_classify_text()` in `app/nodes/classify_node.py` — the function signature `(str) → str` stays the same.

### Add a new workflow step

1. Create a node in `app/nodes/`.
2. Decorate with `@idempotent` and `@with_retry`.
3. Register the node and its edges in `app/graph/workflow_graph.py`.
4. (Optional) Add a compensation handler in `compensation_nodes.py`.

### Connect to a real database

Replace the `_STORE` dict in `save_node.py` with your ORM / client. The `undo_save_result` compensation should issue a matching `DELETE`.

---

## License

MIT
