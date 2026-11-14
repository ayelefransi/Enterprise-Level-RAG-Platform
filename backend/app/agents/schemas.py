"""Structured data contracts exchanged between agents through shared state.

Agents never pass free-form messages. Each agent's input is a typed slice of
``AgentState`` and its output is one of these models (serialised to dicts in
state so LangGraph can merge and checkpoint it).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

WorkflowName = Literal["simple", "complex_research", "corrective", "comparative", "conversational", "multi_hop"]
WORKFLOWS: List[str] = ["simple", "complex_research", "corrective", "comparative", "conversational", "multi_hop"]


class QueryUnderstanding(BaseModel):
    original_query: str
    normalized_query: str
    search_queries: List[str] = Field(default_factory=list, max_length=8)
    entities: List[str] = Field(default_factory=list)
    category: Literal["factual", "analytical", "comparative", "procedural", "multi_hop",
                      "conversational", "chitchat", "out_of_scope"] = "factual"
    intent: str = ""
    required_evidence: Literal["single_passage", "multi_passage", "multi_document", "cross_reference"] = "single_passage"
    complexity: Literal["low", "medium", "high"] = "low"
    is_ambiguous: bool = False
    clarification_question: Optional[str] = None
    is_follow_up: bool = False
    resolved_query: Optional[str] = None
    target_documents: List[str] = Field(default_factory=list)

    @field_validator("search_queries")
    @classmethod
    def _dedupe(cls, v: List[str]) -> List[str]:
        seen, out = set(), []
        for q in v:
            k = q.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(q.strip())
        return out


class PlanTask(BaseModel):
    id: str
    description: str
    kind: Literal["retrieve", "extract", "compare", "verify", "synthesize", "hop"] = "retrieve"
    query: str = ""
    target_document: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)


class Plan(BaseModel):
    goal: str
    tasks: List[PlanTask] = Field(default_factory=list, max_length=12)
    rationale: str = ""

    def validate_dependencies(self) -> "Plan":
        ids = {t.id for t in self.tasks}
        for t in self.tasks:
            t.depends_on = [d for d in t.depends_on if d in ids and d != t.id]
        # break cycles: a task may only depend on tasks listed before it
        order = {t.id: i for i, t in enumerate(self.tasks)}
        for t in self.tasks:
            t.depends_on = [d for d in t.depends_on if order[d] < order[t.id]]
        return self


class Evidence(BaseModel):
    evidence_id: str
    chunk_id: str
    text: str
    source_doc: str = ""
    source_doc_id: str = ""
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    scores: Dict[str, float] = Field(default_factory=dict)   # dense, sparse, rrf, rerank, mmr
    retrieval_method: str = "hybrid"
    query: str = ""
    task_id: Optional[str] = None
    injection_flags: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    index: int
    evidence_id: str
    chunk_id: str
    source_doc: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    excerpt: str = ""


class GenerationOutput(BaseModel):
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    facts: List[str] = Field(default_factory=list)
    inferences: List[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    format: Literal["prose", "report", "comparison"] = "prose"


class ClaimVerdict(BaseModel):
    claim: str
    status: Literal["supported", "unsupported", "contradicted"]
    evidence_ids: List[str] = Field(default_factory=list)
    cited_indices: List[int] = Field(default_factory=list)
    entailment_score: Optional[float] = None   # model output, NOT a calibrated probability
    contradiction_score: Optional[float] = None
    method: str = ""
    note: str = ""


class CitationError(BaseModel):
    index: int
    problem: Literal["unknown_source", "does_not_support", "out_of_range"]
    claim: str = ""


class VerificationReport(BaseModel):
    status: Literal["passed", "partial", "failed", "skipped"]
    method: str
    claims: List[ClaimVerdict] = Field(default_factory=list)
    supported: int = 0
    unsupported: int = 0
    contradicted: int = 0
    citation_errors: List[CitationError] = Field(default_factory=list)
    supported_ratio: float = 0.0
    note: str = ""


class RoutingDecision(BaseModel):
    workflow: str
    action: Literal["run", "clarify", "insufficient", "direct"] = "run"
    reason: str
    agents_planned: List[str] = Field(default_factory=list)
    agents_skipped: Dict[str, str] = Field(default_factory=dict)
    overridden_by_user: bool = False


class ReviewDecision(BaseModel):
    action: Literal["accept", "re_research", "regenerate", "insufficient"]
    reason: str
    followup_queries: List[str] = Field(default_factory=list)


class ContextStats(BaseModel):
    input_chunks: int = 0
    output_chunks: int = 0
    duplicates_removed: int = 0
    mmr_dropped: int = 0
    parents_expanded: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    token_savings_pct: float = 0.0
    information_loss_risk: Literal["low", "medium", "high"] = "low"
    dropped_sources: List[str] = Field(default_factory=list)


class ComparisonFinding(BaseModel):
    topic: str
    positions: Dict[str, str] = Field(default_factory=dict)  # document → statement
    relation: Literal["agree", "contradict", "differ", "only_one_source"] = "differ"
    evidence_ids: List[str] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    documents: List[str] = Field(default_factory=list)
    findings: List[ComparisonFinding] = Field(default_factory=list)
    contradictions: int = 0
    method: str = ""


class AgentRunRecord(BaseModel):
    """One execution of one agent — drives the Execution Explorer."""
    exec_id: str
    agent_id: str
    status: Literal["completed", "failed", "skipped", "timeout", "cancelled", "fallback"]
    sequence: int = 0
    parallel_group: Optional[str] = None
    activation_reason: str = ""
    decision_summary: str = ""
    input: Dict = Field(default_factory=dict)
    output: Dict = Field(default_factory=dict)
    tools: List[str] = Field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    method: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    retries: int = 0
    error: Optional[str] = None
    started_at: str = ""
    finished_at: str = ""


class ToolCallRecord(BaseModel):
    call_id: str
    exec_id: str
    agent_id: str
    tool: str
    status: Literal["ok", "error", "denied", "timeout", "rate_limited"]
    args: Dict = Field(default_factory=dict)
    result_summary: Dict = Field(default_factory=dict)
    latency_ms: float = 0.0
    retries: int = 0
    error: Optional[str] = None
