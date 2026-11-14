# Implementation Roadmap and Status

Status as of 2026-11-14. ✅ = implemented and covered by tests or live verification. 🟡 = implemented but not verified against the real dependency. ⬜ = not done.

## Phase status

| Phase | Status | Notes |
|---|---|---|
| 1. Audit & design | ✅ | Audit findings in `MULTI_AGENT_ARCHITECTURE.md` §1, including the grounder bug (fixed) |
| 2. LangGraph orchestration & shared state | ✅ | Typed `AgentState` with reducers; top-level graph + 6 workflow subgraphs |
| 3. Supervisor & specialized agents | ✅ | 11 agents, contracts in `registry.py` / `schemas.py` |
| 4. Tools & advanced retrieval | ✅ / 🟡 | Tool registry with permissions, validation, timeouts, retries, rate limits ✅. Chroma ✅ (live). pgvector adapter 🟡: code written, not run against PostgreSQL in this pass (Docker daemon unavailable) |
| 5. Research, corrective, multi-hop | ✅ | Parallel `Send` waves, dependency-aware tasks, context grading + re-query, bridge-entity hops |
| 6. Generation & verification | ✅ / 🟡 | Citation validation, claim verification, verify→re-research/regenerate loop ✅. NLI cross-encoder path 🟡 (needs `sentence-transformers`; tests force the documented fallbacks). Token streaming 🟡: SSE plumbing is tested, but provider streaming was not exercised against live Gemini/Groq/OpenRouter (no keys) |
| 7. Memory & persistent history | ✅ / 🟡 | PostgreSQL/SQLite memory + history ✅. Redis-backed short-term store 🟡 (falls back to in-process TTL cache when `REDIS_URL` is unset; not run against Redis) |
| 8. Observability & explorer | ✅ / 🟡 | Correlation IDs, persisted events, explorer UI ✅. OTel spans via the API ✅; OTLP export 🟡 (needs exporter package + endpoint) |
| 9. Frontend | ✅ | All 12 sections; React Flow graphs; build + type-check pass; chat/explorer verified in a browser |
| 10. Security, tests, deployment | ✅ / 🟡 | 60 backend tests pass. Dockerfiles + compose written 🟡 (not built here) |

## Tests (`backend/tests`, 60 passing)

- **Agents and policies:** supervisor routing for every category, review loop branches, query classification, plan dependency validation.
- **Tools:** permissions (wrong agent, disabled tool, role), input validation, rate limiting, forbidden filter keys.
- **Retrieval:** quality (recall@3 on a labelled mini-corpus), inflection matching (regression), parent-child expansion, collection scoping, document ACL.
- **Tenancy:** isolation in retrieval, API (runs, documents, memory, cancellation), and workspace membership.
- **State:** evidence reducer; no duplicated agent runs across subgraph boundaries.
- **Workflows:** all six end-to-end, asserting the expected node sequence, parallel groups, hops, re-query, comparison contradictions and memory turns.
- **Failure scenarios:**
  - no results
  - empty workspace
  - agent timeout
  - provider unavailable (HTTP 503 with retries)
  - verifier rejection loop
  - malformed structured output
  - cancellation
  - cross-workspace access
- **API:** sync query, SSE stream, run inspection, agent config rules, role enforcement.

LLM behaviour in tests comes from a scripted provider; no network is used.

## Deviations from the brief (deliberate)

- **Tailwind + shadcn/ui not adopted.** The existing hand-written design system was kept and extended (`styles/agents.css`). Rewriting every component offered no functional gain.
- **Celery not used.** Ingestion runs in a worker thread per request; no other workload needs a queue yet.
- **RAGAS is optional.** Metrics are computed natively; RAGAS scores are added when `ragas` + `datasets` are installed and RAGAS has an LLM configured.

## Remaining work (not done — do not treat as complete)

1. **Real authentication.** `AUTH_MODE=token` supports hashed bearer tokens, but there is no OIDC/SSO and no UI login, so the UI only works in `dev` mode.
2. **Live verification against PostgreSQL + pgvector and Redis** (start with `docker compose up`).
3. **Install and benchmark the model-backed scorers:** cross-encoder reranker, NLI verifier, bge embeddings. Without them the platform reports lexical fallbacks, which are much weaker.
4. **Cancellation is cooperative** (agent boundaries) and process-local. A multi-worker deployment needs the run registry in Redis.
5. **Re-embed legacy chunks.** They were indexed with bge (1024-d). When `EMBEDDING_MODE=hashing` they are searchable through BM25 only until re-uploaded.
6. **Async ingestion** (status polling instead of a blocking upload) for large files.
7. **A knowledge-graph extractor beyond regex entities** (currently co-occurrence of capitalised phrases, labelled as such in the UI).
8. **Partial traces for runs stopped mid-workflow.** These keep their events but not the agent runs inside the interrupted subgraph.
9. **Frontend tests** (none yet) and code-splitting (the bundle is >500 kB).
