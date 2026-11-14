# Workflow Design

All graphs are defined in `backend/app/agents/graphs.py`. Each workflow is its own `StateGraph`, compiled and mounted in the top-level graph through `workflow_node()`. That wrapper returns only the subgraph's delta, so append-only reducers never duplicate entries.

## Top level

```
memory_load → understand → dispatch ─┬─ clarify ──────────────┐
                                     ├─ insufficient/direct ──┤
                                     └─ wf_<workflow> → evaluate → memory_update → finalize → END
```

`dispatch` (supervisor) chooses as follows. A workflow forced by the user always wins.

| Condition (from `QueryUnderstanding`) | Route |
|---|---|
| no indexed, accessible documents in scope | insufficient (transparent refusal) |
| greeting / meta question | direct (no retrieval) |
| ambiguous + clarification question | clarify |
| category `comparative` | D comparative |
| category `multi_hop` or evidence `cross_reference` | F multi-hop |
| follow-up of the conversation | E conversational |
| complexity `high` or category `analytical` | B complex research |
| complexity `medium` or `procedural` | C corrective |
| otherwise | A simple |

The decision records the agents it activates and why each other agent was skipped. The explorer shows this.

## Shared tail and the verification loop

Every workflow ends with `rerank → optimize → generate → verify → review`. `review` (supervisor) then picks one of:

- **accept** → leave the subgraph.
- **re_research** → back to the workflow's retrieval node. Unsupported claims become follow-up queries, and `research_iteration` is incremented.
- **regenerate** → back to `generate`, with a hint listing the unsupported claims.
- **insufficient** → leave with the transparent no-evidence answer.

Termination is bounded on several levels:

- `max_iterations` (2) and `max_research_iterations` (2).
- `MAX_CORRECTIVE` (2) and `MAX_HOPS` (3).
- The LangGraph `recursion_limit` (80).
- The run `ExecutionBudget`: tokens, LLM calls, agent steps and a deadline.

If the loop exhausts its budget without passing, the answer is returned with a visible warning and the unsupported claims flagged.

## A — Simple
`retrieve → [tail]`

## B — Complex research
```
plan → (Send × ready tasks) research_worker ⇉ aggregate ─┐   (repeat while dependency-ready tasks exist)
                                                         └→ research_gate → [new broadened tasks → workers] → [tail]
```
Tasks whose dependencies are satisfied form a **wave** and run concurrently through LangGraph `Send`; workers in a wave share a `parallel_group`. A dependent task's query is enriched with entities discovered by its prerequisites. `research_gate` adds broadened follow-up tasks for subtasks that found nothing, bounded by the research iteration limit.

## C — Corrective
`retrieve → grade_context →(not relevant & attempts < 2) requery → retrieve … → [tail]`

Grading uses query-term coverage of the top evidence, plus a one-word LLM grade when a provider is available. `requery` rewrites the query with the LLM, or falls back to keyword expansion using the missing terms.

## D — Comparative
`plan (one task per document) → Send research_worker per document ⇉ aggregate → compare → [tail]`

Documents named in the question are fuzzy-matched to accessible documents; if fewer than two match, all accessible documents are used (up to 5). `compare` pulls the most query-relevant statements per document and runs pairwise `detect_contradictions` (NLI or lexical polarity/number checks). The context optimizer guarantees every document stays represented, and generation writes a structured report: summary, agreements, contradictions, gaps.

## E — Conversational
Memory is loaded at the top level, and the query understanding agent resolves the follow-up against the history. The workflow then retrieves with the resolved query, generates with the recent turns as reference-only context, and `memory_update` stores the turn plus a 30-day conversation summary.

## F — Multi-hop
`plan → hop_retrieve(1) → extract_bridge → hop_retrieve(2) → … → [tail]`

`extract_bridge` finds entities in the last hop's evidence that were not in the question; the next hop searches for them. The loop stops at 3 hops, when a hop finds nothing new, or when no bridge entity remains.

## Streaming and cancellation
- `POST /api/agents/query/stream` emits SSE `meta`, `agent` (execution events), `token` (generation deltas) and `final`.
- `POST /api/agents/runs/{id}/cancel` sets the run's cancel flag. Every agent checks it before starting, so cancellation takes effect at the next agent boundary; an in-flight LLM call is not interrupted.
- When the SSE client disconnects, the run is cancelled.
