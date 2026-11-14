"""Agent specifications (contracts) and per-workspace runtime configuration."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AgentSpec(BaseModel):
    id: str
    name: str
    responsibility: str
    input_fields: List[str]
    output_fields: List[str]
    output_schema: str
    tools: List[str] = Field(default_factory=list)
    optional: bool = False           # can be disabled in Agent Studio
    uses_llm: bool = True
    fallback: str = ""               # what happens without an LLM / on failure
    model_tier: Literal["small", "large", "none"] = "small"
    timeout_s: float = 30.0


class AgentConfig(BaseModel):
    enabled: bool = True
    provider: Optional[str] = None   # None → first available provider in priority order
    model: Optional[str] = None      # None → tier default for the chosen provider
    temperature: float = 0.0
    max_tokens: int = 800
    timeout_s: Optional[float] = None
    max_retries: int = 1
    tools: Optional[List[str]] = None  # restrict to a subset of the spec's tools
    params: Dict[str, float] = Field(default_factory=dict)


# Tier → model per provider. "large" uses the provider's configured default model.
TIER_MODELS: Dict[str, Dict[str, str]] = {
    "small": {
        "groq": "llama-3.1-8b-instant",
        "gemini": "gemini-2.0-flash-lite",
        "openrouter": "meta-llama/llama-3.1-8b-instruct:free",
        "huggingface": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "large": {},
}

AGENT_SPECS: Dict[str, AgentSpec] = {s.id: s for s in [
    AgentSpec(
        id="supervisor", name="Supervisor Agent",
        responsibility="Selects the workflow, dispatches agents, reviews verification results, "
                       "decides on re-research / regeneration, and terminates the run.",
        input_fields=["understanding", "memory_context", "verification", "iteration", "research_iteration"],
        output_fields=["route", "review", "workflow"], output_schema="RoutingDecision | ReviewDecision",
        uses_llm=False, model_tier="none", timeout_s=5,
        fallback="Deterministic policy over the structured classification and verification report.",
    ),
    AgentSpec(
        id="query_understanding", name="Query Understanding Agent",
        responsibility="Classifies the query, detects intent/entities/ambiguity, resolves follow-ups "
                       "against history, rewrites it into search queries and estimates complexity.",
        input_fields=["query", "history", "memory_context"], output_fields=["understanding"],
        output_schema="QueryUnderstanding", tools=["extract_entities"], model_tier="small", timeout_s=20,
        fallback="Rule-based classifier (keywords, entity regex, pronoun-based follow-up detection).",
    ),
    AgentSpec(
        id="planner", name="Planning Agent",
        responsibility="Decomposes complex questions into dependency-aware subtasks.",
        input_fields=["understanding"], output_fields=["plan"], output_schema="Plan",
        tools=["list_documents"], model_tier="small", timeout_s=25,
        fallback="Template plans per category (per-document retrieval for comparisons, hop chain for multi-hop).",
    ),
    AgentSpec(
        id="retrieval", name="Retrieval Agent",
        responsibility="Hybrid dense+BM25 retrieval with RRF, metadata filtering, multi-query expansion "
                       "and parent-child retrieval. Returns structured evidence with scores.",
        input_fields=["understanding", "plan", "collection_ids", "document_ids"], output_fields=["evidence"],
        output_schema="List[Evidence]",
        tools=["dense_search", "sparse_search", "hybrid_search", "metadata_search", "retrieve_document",
               "retrieve_document_sections", "expand_parent_context"],
        uses_llm=False, model_tier="none", timeout_s=30,
    ),
    AgentSpec(
        id="research", name="Research Agent",
        responsibility="Executes research subtasks (in parallel when independent), grades context, finds "
                       "missing information and bridge entities, compares evidence across sources and "
                       "detects conflicts.",
        input_fields=["plan", "evidence", "understanding"],
        output_fields=["evidence", "task_results", "research_notes", "comparison", "context_grade"],
        output_schema="List[Evidence] + ComparisonReport",
        tools=["search_collection", "hybrid_search", "find_related_chunks", "expand_parent_context",
               "compare_documents", "extract_entities", "extract_claims", "compare_evidence",
               "detect_contradictions"],
        model_tier="large", timeout_s=60,
        fallback="Lexical grading/entity extraction; NLI or lexical contradiction detection.",
    ),
    AgentSpec(
        id="reranking", name="Reranking Agent",
        responsibility="Cross-encoder scoring of candidates, reordering, irrelevant-candidate removal and "
                       "rank-change tracking.",
        input_fields=["evidence", "understanding"], output_fields=["ranked_evidence"],
        output_schema="List[Evidence]", tools=["cross_encoder_rerank"], uses_llm=False, model_tier="none",
        timeout_s=45, optional=True,
        fallback="Keeps RRF order when no cross-encoder is reachable (reported as method=rrf_passthrough).",
    ),
    AgentSpec(
        id="context_optimizer", name="Context Optimization Agent",
        responsibility="Deduplicates, applies MMR, expands parents when needed, compresses within the "
                       "context budget while preserving citations; tracks token savings and loss risk.",
        input_fields=["ranked_evidence"], output_fields=["context", "context_stats"],
        output_schema="List[Evidence] + ContextStats", tools=["expand_parent_context"], uses_llm=False,
        model_tier="none", timeout_s=30, optional=True,
    ),
    AgentSpec(
        id="generation", name="Generation Agent",
        responsibility="Writes the evidence-grounded answer with inline citations, separating facts from "
                       "inferences and declaring insufficient evidence. Supports streaming.",
        input_fields=["context", "understanding", "history", "comparison", "regeneration_hint"],
        output_fields=["generation"], output_schema="GenerationOutput", model_tier="large", timeout_s=90,
        fallback="Transparent 'no provider' / insufficient-evidence response; never fabricated citations.",
    ),
    AgentSpec(
        id="verification", name="Verification Agent",
        responsibility="Splits the answer into claims, finds supporting evidence for each, checks "
                       "entailment, validates citations and flags unsupported or contradicted claims.",
        input_fields=["generation", "context"], output_fields=["verification"],
        output_schema="VerificationReport", tools=["extract_claims", "verify_claim", "validate_citation",
                                                    "evaluate_groundedness"],
        model_tier="small", timeout_s=60,
        fallback="NLI cross-encoder if installed, else independent LLM judge, else lexical entailment.",
    ),
    AgentSpec(
        id="evaluation", name="Evaluation Agent",
        responsibility="Computes per-run quality metrics (faithfulness, relevancy, citation correctness, "
                       "groundedness, context precision proxy, latency, tokens, cost) and offline "
                       "dataset metrics (recall@K, MRR, NDCG, context recall).",
        input_fields=["generation", "verification", "context", "agent_runs"], output_fields=["evaluation"],
        output_schema="Dict[str, float]", uses_llm=False, model_tier="none", optional=True, timeout_s=15,
    ),
    AgentSpec(
        id="memory", name="Memory Agent",
        responsibility="Loads short-term (conversation, task state) and long-term (approved preferences, "
                       "summaries, KB selections) memory scoped to the user and workspace; writes "
                       "conversation summaries after the run.",
        input_fields=["conversation_id", "user_id", "workspace_id", "query"],
        output_fields=["memory_context", "history"], output_schema="List[MemoryItem]",
        tools=["retrieve_memory", "save_memory", "update_memory", "delete_memory"],
        uses_llm=False, model_tier="none", optional=True, timeout_s=10,
    ),
]}

# Which graph nodes belong to which agent (several nodes can share one agent).
NODE_AGENT: Dict[str, str] = {
    "memory_load": "memory", "memory_update": "memory",
    "understand": "query_understanding", "requery": "query_understanding",
    "dispatch": "supervisor", "review": "supervisor", "clarify": "supervisor", "insufficient": "supervisor",
    "research_gate": "supervisor", "finalize": "supervisor",
    "plan": "planner",
    "retrieve": "retrieval", "doc_retrieve": "retrieval", "hop_retrieve": "retrieval",
    "research_worker": "research", "aggregate": "research", "grade_context": "research",
    "extract_bridge": "research", "compare": "research",
    "rerank": "reranking", "optimize": "context_optimizer",
    "generate": "generation", "verify": "verification", "evaluate": "evaluation",
}


def default_configs() -> Dict[str, AgentConfig]:
    cfgs = {aid: AgentConfig() for aid in AGENT_SPECS}
    cfgs["generation"] = AgentConfig(temperature=0.2, max_tokens=1500)
    cfgs["research"] = AgentConfig(max_tokens=1000, params={"max_research_iterations": 2, "max_parallel": 4})
    cfgs["retrieval"] = AgentConfig(params={"top_k": 20, "dense_top_k": 30, "sparse_top_k": 30, "rrf_k": 60})
    cfgs["reranking"] = AgentConfig(params={"top_k": 10, "min_score": -5.0})
    cfgs["context_optimizer"] = AgentConfig(params={"final_top_k": 6, "mmr_lambda": 0.7,
                                                    "max_context_tokens": 3000})
    cfgs["verification"] = AgentConfig(max_tokens=1200, params={"pass_ratio": 0.8})
    cfgs["supervisor"] = AgentConfig(params={"max_iterations": 2})
    return cfgs
