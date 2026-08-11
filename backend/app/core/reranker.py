"""Cross-encoder reranking module.

Passes top candidates through a cross-encoder model to get
true relevance scores (not just embedding similarity).
Supports HuggingFace Inference API or local model.
"""

import logging
from typing import List, Tuple, Optional
from datetime import datetime

import httpx

from app.models.trace import ScoredChunk, RerankTrace
from app.config import settings, pipeline_config

logger = logging.getLogger(__name__)

_local_reranker = None


def rerank(
    query: str,
    chunks: List[ScoredChunk],
    top_k: Optional[int] = None,
) -> Tuple[List[ScoredChunk], RerankTrace]:
    """Rerank chunks using cross-encoder.

    Args:
        query: The search query
        chunks: Candidates to rerank
        top_k: Number to keep after reranking

    Returns:
        (reranked_chunks, trace)
    """
    top_k = top_k or pipeline_config.rerank_top_k

    trace = RerankTrace(
        started_at=datetime.utcnow().isoformat(),
        before_rerank=chunks[:20],  # Show top 20 in trace
        model_used=pipeline_config.reranker_model,
    )

    if not chunks:
        trace.after_rerank = []
        trace.completed_at = datetime.utcnow().isoformat()
        return [], trace

    # Try API first, fall back to local
    try:
        scored = _rerank_api(query, chunks)
    except Exception as e:
        logger.warning(f"API reranking failed: {e}, trying local")
        try:
            scored = _rerank_local(query, chunks)
        except Exception as e2:
            logger.error(f"Local reranking also failed: {e2}, returning original order")
            scored = [(chunk, chunk.score) for chunk in chunks]

    # Sort by reranker score (descending)
    scored.sort(key=lambda x: x[1], reverse=True)

    # Take top-k
    reranked = []
    for chunk, score in scored[:top_k]:
        reranked.append(chunk.model_copy(update={"score": round(score, 4)}))

    trace.after_rerank = reranked
    trace.completed_at = datetime.utcnow().isoformat()

    logger.info(f"Reranked {len(chunks)} -> {len(reranked)} chunks")
    return reranked, trace


def _rerank_api(
    query: str,
    chunks: List[ScoredChunk],
) -> List[Tuple[ScoredChunk, float]]:
    """Rerank via HuggingFace Inference API."""
    api_key = settings.huggingface_api_key
    if not api_key:
        raise ValueError("No HuggingFace API key for reranking")

    model = pipeline_config.reranker_model
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {api_key}"}

    # Send pairs for cross-encoder scoring
    pairs = [{"text": query, "text_pair": chunk.text} for chunk in chunks]

    try:
        response = httpx.post(
            url,
            json={"inputs": pairs, "options": {"wait_for_model": True}},
            headers=headers,
            timeout=60.0,
        )
        response.raise_for_status()
        scores = response.json()

        results = []
        for i, chunk in enumerate(chunks):
            if isinstance(scores[i], list):
                # Some models return [{label, score}, ...]
                score = max(s.get("score", 0) for s in scores[i])
            elif isinstance(scores[i], dict):
                score = scores[i].get("score", 0)
            else:
                score = float(scores[i])
            results.append((chunk, score))

        return results
    except httpx.HTTPStatusError as e:
        raise ValueError(f"Reranker API error {e.response.status_code}: {e.response.text}")


def _rerank_local(
    query: str,
    chunks: List[ScoredChunk],
) -> List[Tuple[ScoredChunk, float]]:
    """Rerank using local cross-encoder model."""
    global _local_reranker

    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ValueError("sentence-transformers not installed for local reranking")

    if _local_reranker is None:
        logger.info(f"Loading local reranker: {pipeline_config.reranker_model}")
        _local_reranker = CrossEncoder(pipeline_config.reranker_model)

    pairs = [(query, chunk.text) for chunk in chunks]
    scores = _local_reranker.predict(pairs)

    return [(chunk, float(score)) for chunk, score in zip(chunks, scores)]
