"""Maximal Marginal Relevance (MMR) diversity filter.

Prevents returning near-duplicate chunks by enforcing diversity
among the final context set. Logs which chunks were dropped and why.
"""

import logging
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime

import numpy as np

from app.models.trace import ScoredChunk, DiversityTrace
from app.core.embedder import embedder
from app.config import pipeline_config

logger = logging.getLogger(__name__)


def mmr_filter(
    chunks: List[ScoredChunk],
    top_k: Optional[int] = None,
    lambda_param: Optional[float] = None,
) -> Tuple[List[ScoredChunk], DiversityTrace]:
    """Apply MMR diversity filtering.

    MMR = argmax[λ * Sim(chunk, query) - (1-λ) * max(Sim(chunk, selected_chunk))]

    Args:
        chunks: Scored chunks from reranking
        top_k: Number of diverse chunks to select
        lambda_param: Balance between relevance (1) and diversity (0)

    Returns:
        (diverse_chunks, trace)
    """
    top_k = top_k or pipeline_config.final_top_k
    lambda_param = lambda_param or pipeline_config.mmr_lambda

    trace = DiversityTrace(
        started_at=datetime.utcnow().isoformat(),
        before_filter=chunks.copy(),
    )

    if len(chunks) <= top_k:
        trace.after_filter = chunks
        trace.completed_at = datetime.utcnow().isoformat()
        return chunks, trace

    # Get embeddings for all chunks
    try:
        chunk_texts = [c.text for c in chunks]
        chunk_embeddings = embedder.embed_texts(chunk_texts)

        if not chunk_embeddings:
            raise ValueError("Empty embeddings")

        embeddings_np = np.array(chunk_embeddings)
    except Exception as e:
        logger.warning(f"MMR embedding failed: {e}, falling back to simple dedup")
        return _simple_dedup(chunks, top_k, trace)

    # Normalize embeddings
    norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    embeddings_norm = embeddings_np / norms

    # Compute pairwise similarities
    sim_matrix = embeddings_norm @ embeddings_norm.T

    # MMR selection
    selected_indices: List[int] = []
    unselected = list(range(len(chunks)))
    dropped: List[Dict[str, Any]] = []

    # Start with the highest-scored chunk
    selected_indices.append(0)
    unselected.remove(0)

    while len(selected_indices) < top_k and unselected:
        best_idx = -1
        best_mmr_score = -float("inf")

        for idx in unselected:
            # Relevance to query (use original reranker score, normalized)
            relevance = chunks[idx].score

            # Max similarity to already selected chunks
            max_sim_to_selected = max(
                float(sim_matrix[idx][sel_idx])
                for sel_idx in selected_indices
            )

            # MMR score
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_idx = idx

        if best_idx >= 0:
            selected_indices.append(best_idx)
            unselected.remove(best_idx)

    # Track dropped chunks
    for idx in unselected:
        if idx < len(chunks):
            # Find which selected chunk it's most similar to
            most_similar_idx = max(
                selected_indices,
                key=lambda sel_idx: float(sim_matrix[idx][sel_idx]),
            )
            similarity = float(sim_matrix[idx][most_similar_idx])

            dropped.append({
                "chunk_id": chunks[idx].chunk_id,
                "text_preview": chunks[idx].text[:100],
                "reason": f"Too similar to chunk {chunks[most_similar_idx].chunk_id} (sim={similarity:.3f})",
                "similarity_score": round(similarity, 4),
                "similar_to_chunk": chunks[most_similar_idx].chunk_id,
            })

    # Build result
    diverse_chunks = [chunks[idx] for idx in selected_indices]

    trace.after_filter = diverse_chunks
    trace.dropped_chunks = dropped
    trace.completed_at = datetime.utcnow().isoformat()

    logger.info(f"MMR: {len(chunks)} -> {len(diverse_chunks)} chunks, dropped {len(dropped)}")
    return diverse_chunks, trace


def _simple_dedup(
    chunks: List[ScoredChunk],
    top_k: int,
    trace: DiversityTrace,
) -> Tuple[List[ScoredChunk], DiversityTrace]:
    """Simple text-based deduplication fallback."""
    seen_texts = set()
    unique: List[ScoredChunk] = []
    dropped: List[Dict[str, Any]] = []

    for chunk in chunks:
        # Simple: check if the first 100 chars are duplicate
        key = chunk.text[:100].strip().lower()
        if key not in seen_texts:
            seen_texts.add(key)
            unique.append(chunk)
        else:
            dropped.append({
                "chunk_id": chunk.chunk_id,
                "text_preview": chunk.text[:100],
                "reason": "Duplicate text content",
                "similarity_score": 1.0,
            })

        if len(unique) >= top_k:
            break

    trace.after_filter = unique
    trace.dropped_chunks = dropped
    trace.completed_at = datetime.utcnow().isoformat()
    return unique, trace
