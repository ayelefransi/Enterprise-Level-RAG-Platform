"""Document and chunk models for the RAG pipeline."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid


class ChunkMetadata(BaseModel):
    """Rich metadata attached to each chunk."""
    source_doc_id: str
    source_doc_name: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    last_updated: Optional[str] = None
    doc_type: str = "text"
    parent_chunk_id: Optional[str] = None
    chunk_index: int = 0
    total_chunks: int = 0
    is_table: bool = False
    heading_path: List[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """A single chunk of text with metadata."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None
    token_count: int = 0


class ParsedSection(BaseModel):
    """A section extracted during layout-aware parsing."""
    title: Optional[str] = None
    content: str
    page_number: Optional[int] = None
    section_type: str = "text"  # text, table, list, heading
    level: int = 0  # heading level (0 = body)
    raw_html: Optional[str] = None


class ParsedDocument(BaseModel):
    """Result of layout-aware document parsing."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    file_type: str
    sections: List[ParsedSection] = Field(default_factory=list)
    raw_text: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    page_count: int = 0
    parsed_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class DocumentUpload(BaseModel):
    """Document upload request."""
    name: str
    file_type: str
    content: Optional[str] = None  # For text-based uploads


class DocumentStatus(BaseModel):
    """Status of a document in the system."""
    id: str
    name: str
    file_type: str
    status: str = "pending"  # pending, parsing, chunking, embedding, indexed, error
    chunk_count: int = 0
    token_count: int = 0
    page_count: int = 0
    error: Optional[str] = None
    uploaded_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    indexed_at: Optional[str] = None


class DocumentDetail(BaseModel):
    """Full document detail with chunks."""
    document: DocumentStatus
    chunks: List[Chunk] = Field(default_factory=list)
    parent_chunks: List[Chunk] = Field(default_factory=list)
