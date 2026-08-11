"""Semantic chunking with parent-child architecture.

Instead of fixed-size splits, this detects topic shifts via embedding
similarity drops between consecutive sentences. It also maintains
parent (full section) → child (semantic sub-chunk) relationships,
so retrieval can use precise small chunks but generation gets full context.
"""

import re
import logging
from typing import List, Optional, Tuple

from app.models.document import ParsedDocument, ParsedSection, Chunk, ChunkMetadata
from app.config import pipeline_config

logger = logging.getLogger(__name__)


def chunk_document(
    doc: ParsedDocument,
    embedder=None,
) -> Tuple[List[Chunk], List[Chunk]]:
    """Chunk a parsed document into parent and child chunks.

    Returns:
        (child_chunks, parent_chunks): child chunks for retrieval,
        parent chunks for generation context.
    """
    parent_chunks: List[Chunk] = []
    child_chunks: List[Chunk] = []

    for section_idx, section in enumerate(doc.sections):
        if not section.content.strip():
            continue

        # --- Create parent chunk (full section) ---
        parent_id = f"{doc.id}_parent_{section_idx}"
        parent_chunk = Chunk(
            id=parent_id,
            text=_build_parent_text(section),
            metadata=ChunkMetadata(
                source_doc_id=doc.id,
                source_doc_name=doc.name,
                section_title=section.title,
                page_number=section.page_number,
                doc_type=doc.file_type,
                is_table=section.section_type == "table",
                heading_path=[section.title] if section.title else [],
                chunk_index=section_idx,
                total_chunks=len(doc.sections),
            ),
        )
        parent_chunk.token_count = _estimate_tokens(parent_chunk.text)
        parent_chunks.append(parent_chunk)

        # --- Create child chunks via semantic splitting ---
        if section.section_type == "table":
            # Tables are kept as single chunks (don't split tables)
            child = Chunk(
                text=section.content,
                metadata=ChunkMetadata(
                    source_doc_id=doc.id,
                    source_doc_name=doc.name,
                    section_title=section.title,
                    page_number=section.page_number,
                    doc_type=doc.file_type,
                    parent_chunk_id=parent_id,
                    is_table=True,
                    heading_path=[section.title] if section.title else [],
                    chunk_index=0,
                    total_chunks=1,
                ),
            )
            child.token_count = _estimate_tokens(child.text)
            child_chunks.append(child)
        else:
            # Semantic splitting for text content
            section_children = _semantic_split(
                text=section.content,
                doc_id=doc.id,
                doc_name=doc.name,
                parent_id=parent_id,
                section_title=section.title,
                page_number=section.page_number,
                doc_type=doc.file_type,
                embedder=embedder,
            )
            child_chunks.extend(section_children)

    logger.info(
        f"Chunked '{doc.name}': {len(parent_chunks)} parents, {len(child_chunks)} children"
    )
    return child_chunks, parent_chunks


def _semantic_split(
    text: str,
    doc_id: str,
    doc_name: str,
    parent_id: str,
    section_title: Optional[str],
    page_number: Optional[int],
    doc_type: str,
    embedder=None,
) -> List[Chunk]:
    """Split text into semantic chunks based on topic shifts.

    If embedder is not available, falls back to sentence-boundary splitting
    with overlap.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunk_size = pipeline_config.chunk_size
    overlap_pct = pipeline_config.chunk_overlap_pct
    overlap_chars = int(chunk_size * 4 * overlap_pct)  # ~4 chars per token

    # --- Semantic splitting with embeddings ---
    if embedder is not None:
        try:
            return _embedding_based_split(
                sentences, embedder, doc_id, doc_name, parent_id,
                section_title, page_number, doc_type, chunk_size
            )
        except Exception as e:
            logger.warning(f"Embedding-based split failed, falling back: {e}")

    # --- Fallback: sentence-boundary splitting with overlap ---
    chunks: List[Chunk] = []
    current_text = ""
    current_tokens = 0

    for i, sentence in enumerate(sentences):
        sent_tokens = _estimate_tokens(sentence)

        if current_tokens + sent_tokens > chunk_size and current_text:
            # Create chunk
            chunks.append(_make_child_chunk(
                current_text.strip(), doc_id, doc_name, parent_id,
                section_title, page_number, doc_type, len(chunks), 0
            ))

            # Keep overlap
            overlap_text = current_text[-overlap_chars:] if overlap_chars > 0 else ""
            current_text = overlap_text + " " + sentence
            current_tokens = _estimate_tokens(current_text)
        else:
            current_text += " " + sentence
            current_tokens += sent_tokens

    # Flush remaining
    if current_text.strip():
        chunks.append(_make_child_chunk(
            current_text.strip(), doc_id, doc_name, parent_id,
            section_title, page_number, doc_type, len(chunks), 0
        ))

    # Set total_chunks
    for chunk in chunks:
        chunk.metadata.total_chunks = len(chunks)

    return chunks


def _embedding_based_split(
    sentences: List[str],
    embedder,
    doc_id: str,
    doc_name: str,
    parent_id: str,
    section_title: Optional[str],
    page_number: Optional[int],
    doc_type: str,
    chunk_size: int,
) -> List[Chunk]:
    """Split based on embedding similarity drops between consecutive sentences."""
    import numpy as np

    if len(sentences) <= 1:
        text = " ".join(sentences)
        return [_make_child_chunk(
            text, doc_id, doc_name, parent_id,
            section_title, page_number, doc_type, 0, 1
        )]

    # Get embeddings for all sentences
    embeddings = embedder.embed_texts(sentences)
    if embeddings is None or len(embeddings) == 0:
        raise ValueError("Embedder returned empty embeddings")

    # Compute cosine similarities between consecutive sentences
    similarities = []
    for i in range(len(embeddings) - 1):
        a = np.array(embeddings[i])
        b = np.array(embeddings[i + 1])
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
        similarities.append(float(sim))

    # Find split points where similarity drops below threshold
    threshold = pipeline_config.semantic_threshold
    split_indices = [0]  # Always start at 0

    for i, sim in enumerate(similarities):
        if sim < threshold:
            split_indices.append(i + 1)

    split_indices.append(len(sentences))  # End boundary

    # Create chunks from split points
    chunks: List[Chunk] = []
    for i in range(len(split_indices) - 1):
        start = split_indices[i]
        end = split_indices[i + 1]
        chunk_sentences = sentences[start:end]
        text = " ".join(chunk_sentences)

        if _estimate_tokens(text) > 0:
            chunks.append(_make_child_chunk(
                text, doc_id, doc_name, parent_id,
                section_title, page_number, doc_type, len(chunks), 0
            ))

    # Merge very small chunks
    chunks = _merge_small_chunks(chunks, min_tokens=50)

    for chunk in chunks:
        chunk.metadata.total_chunks = len(chunks)

    return chunks


def _merge_small_chunks(chunks: List[Chunk], min_tokens: int = 50) -> List[Chunk]:
    """Merge chunks that are too small with their neighbor."""
    if len(chunks) <= 1:
        return chunks

    merged: List[Chunk] = []
    buffer = chunks[0]

    for chunk in chunks[1:]:
        if buffer.token_count < min_tokens:
            buffer.text = buffer.text + " " + chunk.text
            buffer.token_count = _estimate_tokens(buffer.text)
        else:
            merged.append(buffer)
            buffer = chunk

    merged.append(buffer)
    return merged


def _make_child_chunk(
    text: str,
    doc_id: str,
    doc_name: str,
    parent_id: str,
    section_title: Optional[str],
    page_number: Optional[int],
    doc_type: str,
    chunk_index: int,
    total_chunks: int,
) -> Chunk:
    """Create a child chunk with metadata."""
    chunk = Chunk(
        text=text,
        metadata=ChunkMetadata(
            source_doc_id=doc_id,
            source_doc_name=doc_name,
            section_title=section_title,
            page_number=page_number,
            doc_type=doc_type,
            parent_chunk_id=parent_id,
            heading_path=[section_title] if section_title else [],
            chunk_index=chunk_index,
            total_chunks=total_chunks,
        ),
    )
    chunk.token_count = _estimate_tokens(text)
    return chunk


def _build_parent_text(section: ParsedSection) -> str:
    """Build parent chunk text including heading."""
    parts = []
    if section.title:
        parts.append(f"## {section.title}")
    parts.append(section.content)
    return "\n\n".join(parts)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    # Use regex for sentence boundary detection
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    # Filter empty
    return [s.strip() for s in sentences if s.strip()]


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token for English)."""
    return max(1, len(text) // 4)
