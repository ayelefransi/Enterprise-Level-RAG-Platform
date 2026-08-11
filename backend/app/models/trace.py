"""Pipeline trace models — the data structure driving the Pipeline Trace UI."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid


class ScoredChunk(BaseModel):
    """A chunk with its retrieval/rerank score."""
    chunk_id: str
    text: str
    score: float
    source_doc: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceStageBase(BaseModel):
    """Base for all trace stages."""
    model_config = {"protected_namespaces": ()}
    stage_name: str
    started_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None
    duration_ms: Optional[float] = None


class QueryRewriteTrace(TraceStageBase):
    """Trace for query rewriting/decomposition."""
    stage_name: str = "query_rewrite"
    original_query: str = ""
    rewritten_query: str = ""
    sub_queries: List[str] = Field(default_factory=list)
    reasoning: Optional[str] = None


class RetrievalTrace(TraceStageBase):
    """Trace for hybrid retrieval."""
    stage_name: str = "retrieval"
    dense_results: List[ScoredChunk] = Field(default_factory=list)
    sparse_results: List[ScoredChunk] = Field(default_factory=list)
    fused_results: List[ScoredChunk] = Field(default_factory=list)
    dense_count: int = 0
    sparse_count: int = 0


class RerankTrace(TraceStageBase):
    """Trace for reranking — shows before/after ordering."""
    stage_name: str = "rerank"
    before_rerank: List[ScoredChunk] = Field(default_factory=list)
    after_rerank: List[ScoredChunk] = Field(default_factory=list)
    model_used: str = ""


class DiversityTrace(TraceStageBase):
    """Trace for MMR diversity filtering."""
    stage_name: str = "diversity"
    before_filter: List[ScoredChunk] = Field(default_factory=list)
    after_filter: List[ScoredChunk] = Field(default_factory=list)
    dropped_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    # Each dropped entry: {chunk_id, reason, similarity_to}


class CompressionTrace(TraceStageBase):
    """Trace for context compression."""
    stage_name: str = "compression"
    before_tokens: int = 0
    after_tokens: int = 0
    compression_ratio: float = 1.0
    compressed_chunks: List[ScoredChunk] = Field(default_factory=list)


class GenerationTrace(TraceStageBase):
    """Trace for generation."""
    stage_name: str = "generation"
    context_chunks: List[ScoredChunk] = Field(default_factory=list)
    system_prompt_preview: str = ""
    provider_used: str = ""
    model_used: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class GroundednessTrace(TraceStageBase):
    """Trace for groundedness checking."""
    stage_name: str = "groundedness"
    verdicts: List[Dict[str, Any]] = Field(default_factory=list)
    overall_score: float = 1.0
    model_used: str = ""


class PipelineTrace(BaseModel):
    """Full pipeline trace for a single query — drives the Pipeline Trace UI."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    total_duration_ms: Optional[float] = None

    # Each stage (None = stage was skipped/disabled)
    query_rewrite: Optional[QueryRewriteTrace] = None
    retrieval: Optional[RetrievalTrace] = None
    rerank: Optional[RerankTrace] = None
    diversity: Optional[DiversityTrace] = None
    compression: Optional[CompressionTrace] = None
    generation: Optional[GenerationTrace] = None
    groundedness: Optional[GroundednessTrace] = None

    # Agentic multi-hop
    agentic_hops: List[Dict[str, Any]] = Field(default_factory=list)

    # Final answer
    answer: str = ""
    provider_used: str = ""
    stages_enabled: List[str] = Field(default_factory=list)
