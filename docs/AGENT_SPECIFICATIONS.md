# Agent Specifications

The source of truth is `backend/app/agents/registry.py` (`AGENT_SPECS`), and the same data is served live at `GET /api/agents`. Every agent runs inside the `agent_node` wrapper (`app/agents/base.py`), which applies the following to all of them:

| Contract element | How it is enforced |
|---|---|
| Unique id | `AgentSpec.id`; graph nodes map to agents via `NODE_AGENT` |
| Input schema | declared `input_fields` of `AgentState`; the wrapper records exactly that slice as the run's structured input |
| Output schema | pydantic models in `app/agents/schemas.py`; LLM output goes through `AgentLLM.structured()` (JSON → validation → one repair → `MalformedOutputError` → deterministic fallback) |
| Tools | `AgentSpec.tools` ∩ per-workspace `AgentConfig.tools`, checked by `ToolExecutor` on every call |
| Status | `completed · fallback · timeout · failed · skipped · cancelled` |
| Errors | caught per agent; `on_error` fallback produces a valid output and the error is recorded |
| Timeout | `AgentConfig.timeout_s` or `AgentSpec.timeout_s`, capped by the run deadline |
| Tokens / cost | summed from that agent's LLM calls; flagged `usage_estimated` when the provider reported none, `unpriced` when the model has no price entry |
| Latency | wall-clock per execution |
| Model config | `provider`, `model`, `temperature`, `max_tokens`, `max_retries`, `params` per workspace (Agent Studio) |

## The agents

| # | Agent | Responsibility | Output | Tools | LLM | Fallback without LLM / on failure |
|---|---|---|---|---|---|---|
| 1 | **Supervisor** | Routing, dispatch, research gate, review after verification, termination | `RoutingDecision`, `ReviewDecision` | — | no (policy) | n/a: deterministic policy |
| 2 | **Query Understanding** | Classification, intent, entities, rewriting, ambiguity, follow-up resolution, complexity | `QueryUnderstanding` | `extract_entities` | small tier | rule-based classifier |
| 3 | **Planner** | Dependency-aware decomposition | `Plan` (`PlanTask.depends_on`) | `list_documents` | small tier (complex research only) | per-workflow template plans |
| 4 | **Retrieval** | Hybrid dense+BM25, RRF, multi-query, metadata filter, parent-child | `List[Evidence]` with dense/sparse/rrf scores | dense/sparse/hybrid/metadata search, retrieve_document(_sections), expand_parent_context | no | n/a |
| 5 | **Research** | Parallel subtasks, context grading, bridge entities, cross-source comparison, contradiction detection | evidence, `task_results`, `ComparisonReport`, `context_grade` | search_collection, find_related_chunks, compare_documents, extract_*, compare_evidence, detect_contradictions | large tier | lexical grading, regex entities, NLI or lexical contradiction detection |
| 6 | **Reranking** (optional) | Cross-encoder scoring, reorder, drop irrelevant, rank-change tracking | `ranked_evidence` | `cross_encoder_rerank` | no | lexical overlap; method reported |
| 7 | **Context Optimizer** (optional) | Dedupe, MMR, parent expansion, extractive compression, token-savings and loss-risk tracking | `context`, `ContextStats` | `expand_parent_context` | no | n/a |
| 8 | **Generation** | Grounded answer, inline citations, facts vs. `(inference)`, insufficient-evidence handling, streaming | `GenerationOutput` | — | large tier | extractive answer quoting top evidence with real citations |
| 9 | **Verification** | Claim splitting, entailment per claim, citation validation, contradiction flags | `VerificationReport` | extract_claims, verify_claim, validate_citation, evaluate_groundedness | small tier (judge) | NLI cross-encoder → independent LLM judge → lexical entailment |
| 10 | **Evaluation** (optional) | Online metrics per run; offline dataset metrics | metrics dict | — | no | n/a |
| 11 | **Memory** (optional) | Scoped short/long-term memory load and update | `history`, `memory_context` | retrieve/save/update/delete_memory | no | n/a |

### Verification details

- **Claims.** Sentences with ≥3 content words, excluding headings and meta sentences.
- **Support.** For each claim, the evidence checked is the cited sources plus the 3 most lexically similar context chunks.
- **Statuses.**
  - `supported`: entailment ≥ threshold (NLI 0.5, lexical 0.6).
  - `contradicted`: the contradiction signal is ≥ 0.5 and exceeds the entailment signal.
  - `unsupported`: anything else.
- **Citation errors.**
  - `out_of_range`: the cited index does not exist.
  - `does_not_support`: the cited source does not entail the claim.
- **Report status.**
  - `passed`: supported ratio ≥ `pass_ratio` (0.8), no contradictions, no out-of-range citations.
  - `partial`: ratio ≥ 0.5 and no contradictions.
  - `failed`: anything else.
- **Scores.** Entailment and contradiction values are raw model or heuristic outputs. They are stored with an explicit "uncalibrated" note and are never shown as probabilities.

### Model tiers

`TIER_MODELS` in the registry routes small-tier agents to fast models: `llama-3.1-8b-instant` on Groq, `gemini-2.0-flash-lite` on Gemini, and an 8B free model on OpenRouter. Large-tier agents use each provider's configured default model. An explicit provider/model set in Agent Studio overrides the tier. The chat UI can override the generation model per request.
