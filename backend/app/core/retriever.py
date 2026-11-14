"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

Runs dense (vector) and sparse (BM25) search in parallel,
then combines them using RRF for the best of both worlds.
"""

import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime

from app.models.trace import ScoredChunk, RetrievalTrace
from app.core.indexer import hybrid_index
from app.core.embedder import embedder
from app.config import pipeline_config

logger = logging.getLogger(__name__)


def hybrid_retrieve(
    query: str,
    dense_top_k: Optional[int] = None,
    sparse_top_k: Optional[int] = None,
    rrf_k: Optional[int] = None,
    where: Optional[dict] = None,
) -> Tuple[List[ScoredChunk], RetrievalTrace]:
    """Run hybrid retrieval and return scored chunks + trace.

    Args:
        query: Search query
        dense_top_k: Number of dense results (default from config)
        sparse_top_k: Number of BM25 results (default from config)
        rrf_k: RRF constant (default from config)

    Returns:
        (fused_results, trace)
    """
    dense_top_k = dense_top_k or pipeline_config.dense_top_k
    sparse_top_k = sparse_top_k or pipeline_config.sparse_top_k
    rrf_k = rrf_k or pipeline_config.rrf_k

    trace = RetrievalTrace(started_at=datetime.utcnow().isoformat())

    # --- Dense search ---
    dense_results: List[ScoredChunk] = []
    if pipeline_config.hybrid_search_enabled:
        try:
            query_embedding = embedder.embed_query(query)
            raw_dense = hybrid_index.search_dense(query_embedding or None, top_k=dense_top_k,
                                                  where=where, query_text=query)

            for chunk_id, score, text, metadata in raw_dense:
                dense_results.append(ScoredChunk(
                    chunk_id=chunk_id,
                    text=text[:500],  # Truncate for trace display
                    score=round(score, 4),
                    source_doc=metadata.get("source_doc_name", ""),
                    page_number=metadata.get("page_number"),
                    section_title=metadata.get("section_title"),
                    metadata=metadata,
                ))

            trace.dense_count = len(dense_results)
            trace.dense_results = dense_results[:10]  # Top 10 for trace
            logger.info(f"Dense search: {len(dense_results)} results")
        except Exception as e:
            logger.error(f"Dense search failed: {e}")
    else:
        logger.info("Dense search disabled")

    # --- Sparse (BM25) search ---
    sparse_results: List[ScoredChunk] = []
    try:
        raw_sparse = hybrid_index.search_sparse(query, top_k=sparse_top_k, where=where)

        for chunk_id, score, text, metadata in raw_sparse:
            sparse_results.append(ScoredChunk(
                chunk_id=chunk_id,
                text=text[:500],
                score=round(score, 4),
                source_doc=metadata.get("source_doc_name", ""),
                page_number=metadata.get("page_number"),
                section_title=metadata.get("section_title"),
                metadata=metadata,
            ))

        trace.sparse_count = len(sparse_results)
        trace.sparse_results = sparse_results[:10]
        logger.info(f"Sparse search: {len(sparse_results)} results")
    except Exception as e:
        logger.error(f"Sparse search failed: {e}")

    # --- Reciprocal Rank Fusion ---
    if pipeline_config.hybrid_search_enabled and dense_results and sparse_results:
        fused = _reciprocal_rank_fusion(dense_results, sparse_results, k=rrf_k)
    elif dense_results:
        fused = dense_results
    else:
        fused = sparse_results

    trace.fused_results = fused[:15]  # Top 15 for trace
    trace.completed_at = datetime.utcnow().isoformat()

    logger.info(f"RRF fused: {len(fused)} results")
    return fused, trace


def _reciprocal_rank_fusion(
    dense: List[ScoredChunk],
    sparse: List[ScoredChunk],
    k: int = 60,
) -> List[ScoredChunk]:
    """Combine dense and sparse results using Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank_i)) for each ranking list containing the chunk.
    """
    # Build chunk lookup
    chunk_map: Dict[str, ScoredChunk] = {}
    rrf_scores: Dict[str, float] = {}

    # Score from dense ranking
    for rank, chunk in enumerate(dense):
        chunk_map[chunk.chunk_id] = chunk
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1.0 / (k + rank + 1)

    # Score from sparse ranking
    for rank, chunk in enumerate(sparse):
        if chunk.chunk_id not in chunk_map:
            chunk_map[chunk.chunk_id] = chunk
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1.0 / (k + rank + 1)

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused = []
    for chunk_id in sorted_ids:
        chunk = chunk_map[chunk_id]
        # Replace score with RRF score for downstream use
        fused_chunk = chunk.model_copy(update={"score": round(rrf_scores[chunk_id], 6)})
        fused.append(fused_chunk)

    return fused
