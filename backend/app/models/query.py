"""Query and response models for the RAG pipeline."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class QueryRequest(BaseModel):
    """Incoming query from the user."""
    query: str
    session_id: Optional[str] = None
    language: str = "en"
    config_overrides: Optional[Dict[str, Any]] = None  # Per-query config overrides


class Citation(BaseModel):
    """A single citation linking a claim to a source chunk."""
    index: int  # [1], [2], etc.
    chunk_id: str
    chunk_text: str
    source_doc: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    relevance_score: float = 0.0


class GroundednessVerdict(BaseModel):
    """Per-sentence groundedness check result."""
    sentence: str
    verdict: str = "supported"  # supported, unsupported, partial
    confidence: float = 1.0
    cited_chunk_ids: List[str] = Field(default_factory=list)
    explanation: Optional[str] = None


class QueryResponse(BaseModel):
    """Complete response with answer, citations, and groundedness."""
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    groundedness: List[GroundednessVerdict] = Field(default_factory=list)
    overall_groundedness_score: float = 1.0
    provider_used: str = "unknown"
    trace_id: str = ""
    language: str = "en"


class SubQuery(BaseModel):
    """A decomposed sub-query for multi-hop retrieval."""
    original: str
    rewritten: str
    sub_queries: List[str] = Field(default_factory=list)
    reasoning: Optional[str] = None
