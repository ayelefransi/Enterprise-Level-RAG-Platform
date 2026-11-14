# Multi-Agent Architecture

## 1. Audit of the starting point (Phase 1)

| Area | What existed | Problem found |
|---|---|---|
| Orchestration | `core/query_engine.py`: fixed linear pipeline, stage toggles | No routing, no state contracts, every query runs every stage |
| "Agentic" mode | `core/agentic.py`: one retrieve→assess loop | Never wired into the API |
| Retrieval | Chroma dense + BM25 + RRF, cross-encoder rerank, MMR, extractive compression | Solid; reused as the retrieval toolset. No tenant filter, no metadata filter |
| Verification | `core/grounder.py` | **Bug:** calls `llm_router.generate()` (returns a tuple) and regexes it → parsing always fails → every sentence is marked `supported`. Verification was effectively a no-op |
| Persistence | Chroma + pickled BM25 on disk | Documents, parent chunks, traces, eval pairs/runs all in-process dicts → lost on restart; parent-child expansion impossible after restart |
| Providers | Gemini / Groq / OpenRouter / HF with fallback | No token usage, no per-call model override, no timeout control, no backoff |
| Security | None | No auth, no tenant isolation, retrieved text inserted raw into prompts |
| Frontend | React 19 + Zustand + custom CSS design system | 4 tabs, single pipeline trace panel |
| Repo hygiene | `backend/.env` tracked despite `.gitignore` | Keys are empty today, but filling them would leak on commit |

Everything that worked is preserved: `/api/query` (legacy pipeline) still runs, now with the grounder bug fixed.

## 2. Target architecture

```
                         ┌──────────────────────────────── FastAPI ────────────────────────────────┐
 Client (React) ──HTTP──▶│ RequestContext (user, org, workspace, role) ── auth + tenant resolution  │
   ▲    SSE events       │                                                                          │
   └─────────────────────│  /api/agents/query[/stream]  ──▶  AgentRuntime.run()                     │
                         └───────────────────────────────────────┬──────────────────────────────────┘
                                                                 │
                         ┌───────────────────── LangGraph (top-level graph) ──────────────────────┐
                         │  memory_load ─▶ supervisor ──(conditional: workflow)──▶ <workflow subgraph> │
                         │                    │ clarify / insufficient                │              │
                         │                    ▼                                        ▼              │
                         │                 finalize ◀───────────────────────── evaluation ─▶ memory_update │
                         └──────────────────────────────────────────────────────────────────────────┘
   Workflow subgraphs (separate StateGraph definitions, shared node functions):
     A simple · B complex_research · C corrective · D comparative · E conversational · F multi_hop
```

### Layers

| Layer | Package | Responsibility |
|---|---|---|
| API | `app/api/routes/agents.py`, `memory.py`, `workspace.py` | HTTP/SSE, request context, cancellation |
| Runtime | `app/agents/runtime.py` | Builds the graph, owns run lifecycle, budgets, cancellation, persistence hand-off |
| Graph | `app/agents/graphs.py` | The top-level graph and six workflow subgraphs |
| Agents | `app/agents/nodes/*.py` | One module per agent. Each node is `async (state, config) -> partial state` |
| Contracts | `app/agents/contracts.py`, `state.py` | Agent specs, typed I/O schemas, shared state with reducers |
| Tools | `app/agents/tools/` | Registry with role permissions, pydantic input validation, timeouts, retries, rate limits |
| Services | `app/services/` | LLM gateway (per-agent model, usage, cost, cache, fallback), memory, tracing, security, vector store adapters |
| Persistence | `app/db/` | SQLAlchemy models, sessions, Alembic migrations |

### Agent communication

Agents never send free-form messages to each other. Every agent:
1. reads typed fields from `AgentState` (a `TypedDict` with reducers),
2. validates its input slice against its declared pydantic input schema,
3. returns a partial state update validated against its output schema.

Parallel branches (research workers, per-document comparison retrieval) are fanned out with LangGraph `Send` and merged by `operator.add` reducers on `evidence`, `agent_runs`, `events`, `tool_calls`.

### Supervisor

The supervisor is a real node, not a prompt prefix. It runs twice per request:
- **Dispatch** (after memory load and query understanding): picks the workflow from the classification (`intent`, `complexity`, `ambiguity`, follow-up), records a routing decision with the reason and the list of agents activated/skipped.
- **Review** (inside every workflow after verification): decides `accept`, `re-research`, `regenerate`, or `insufficient` based on verification results and remaining budget.

Termination is guaranteed by `max_iterations`, `max_research_iterations`, the LangGraph `recursion_limit`, a token budget and a wall-clock deadline. Any of these trips → the supervisor finalizes with what it has and says so.

### Model routing

Each agent has an `AgentConfig` (provider, model, temperature, max_tokens, timeout, enabled). Defaults put classification/planning/verification-judge on small fast models and generation/research on larger ones. Configs are persisted per workspace (`agent_configurations`) and editable in Agent Studio.

When no LLM provider is configured, agents that have a deterministic fallback (query understanding, planning, verification via NLI/lexical, evaluation) still run, and generation returns a transparent "no provider" response. The fallback used is recorded in the agent run (`method` field), never hidden.

### Observability

Every run has a `correlation_id` (also returned as `X-Correlation-ID`). `services/tracing.py` emits:
- OpenTelemetry spans (one per agent, one per tool call) when the OTel SDK is configured,
- structured JSON logs carrying `correlation_id`,
- `workflow_events` rows + live SSE events for the Execution Explorer.

Only structured inputs/outputs and short decision summaries are stored — no hidden reasoning.

## 3. Key decisions

| Decision | Why |
|---|---|
| LangGraph subgraphs per workflow, shared node functions | Satisfies "separate graph definitions" without duplicating agent logic |
| Sync SQLAlchemy 2.0, writes off the event loop via `asyncio.to_thread` | Works with Postgres (prod) and SQLite (dev/tests) with one model set; avoids async-driver divergence |
| Keep the custom CSS design system instead of migrating to Tailwind + shadcn | The existing system is coherent and complete; a migration would rewrite every component for no functional gain. Documented as a deviation |
| Verification uses an NLI cross-encoder when `sentence-transformers` is installed, otherwise an independent LLM judge (different agent config than generation), otherwise a lexical entailment heuristic | Independent of the generator; the method used is always reported; scores are labelled uncalibrated |
| Header-based identity with DB-checked membership (`AUTH_MODE=dev` seeds a default user) | Real IdP (OIDC) integration is out of scope for this pass and is listed as remaining work |
