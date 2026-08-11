"""Context compression — reduce noise and token cost.

Extracts only the sentences from each chunk that are relevant to the query,
discarding boilerplate/tangential content before it enters the LLM prompt.
"""

import logging
import re
from typing import List, Tuple, Optional
from datetime import datetime

from app.models.trace import ScoredChunk, CompressionTrace
from app.config import pipeline_config

logger = logging.getLogger(__name__)


def compress_context(
    query: str,
    chunks: List[ScoredChunk],
    llm_provider=None,
) -> Tuple[List[ScoredChunk], CompressionTrace]:
    """Compress chunks to only query-relevant sentences.

    Uses extractive compression (sentence scoring) as default.
    Optionally uses a small LLM for abstractive compression.

    Returns:
        (compressed_chunks, trace)
    """
    trace = CompressionTrace(started_at=datetime.utcnow().isoformat())

    before_tokens = sum(_estimate_tokens(c.text) for c in chunks)
    trace.before_tokens = before_tokens

    if not chunks:
        trace.after_tokens = 0
        trace.compression_ratio = 1.0
        trace.completed_at = datetime.utcnow().isoformat()
        return [], trace

    # Try LLM compression first if provider available
    if llm_provider is not None:
        try:
            compressed = _llm_compress(query, chunks, llm_provider)
            after_tokens = sum(_estimate_tokens(c.text) for c in compressed)
            trace.after_tokens = after_tokens
            trace.compression_ratio = round(after_tokens / max(before_tokens, 1), 3)
            trace.compressed_chunks = compressed
            trace.completed_at = datetime.utcnow().isoformat()
            return compressed, trace
        except Exception as e:
            logger.warning(f"LLM compression failed: {e}, using extractive")

    # Extractive compression: score sentences by query relevance
    compressed = _extractive_compress(query, chunks)

    after_tokens = sum(_estimate_tokens(c.text) for c in compressed)
    trace.after_tokens = after_tokens
    trace.compression_ratio = round(after_tokens / max(before_tokens, 1), 3)
    trace.compressed_chunks = compressed
    trace.completed_at = datetime.utcnow().isoformat()

    logger.info(f"Compressed: {before_tokens} -> {after_tokens} tokens ({trace.compression_ratio}x)")
    return compressed, trace


def _extractive_compress(
    query: str,
    chunks: List[ScoredChunk],
) -> List[ScoredChunk]:
    """Extract only query-relevant sentences from each chunk."""
    query_terms = set(query.lower().split())

    compressed = []
    for chunk in chunks:
        sentences = re.split(r'(?<=[.!?])\s+', chunk.text)

        if len(sentences) <= 2:
            # Too short to compress
            compressed.append(chunk)
            continue

        # Score each sentence by term overlap with query
        scored_sentences = []
        for sent in sentences:
            sent_terms = set(sent.lower().split())
            overlap = len(query_terms & sent_terms)
            scored_sentences.append((sent, overlap))

        # Keep sentences with any overlap + first and last for context
        relevant = []
        for i, (sent, score) in enumerate(scored_sentences):
            if score > 0 or i == 0 or i == len(scored_sentences) - 1:
                relevant.append(sent)

        # If we'd keep everything, just return original
        if len(relevant) >= len(sentences) * 0.8:
            compressed.append(chunk)
        else:
            compressed_text = " ".join(relevant)
            compressed.append(chunk.model_copy(update={"text": compressed_text}))

    return compressed


def _llm_compress(
    query: str,
    chunks: List[ScoredChunk],
    llm_provider,
) -> List[ScoredChunk]:
    """Use a small LLM to extract relevant sentences."""
    compressed = []

    for chunk in chunks:
        if _estimate_tokens(chunk.text) < 100:
            compressed.append(chunk)
            continue

        prompt = f"""Extract only the sentences from the following text that are directly relevant to answering the question. Return just the relevant sentences, nothing else.

Question: {query}

Text:
{chunk.text}

Relevant sentences:"""

        try:
            result = llm_provider.generate_sync(prompt, max_tokens=500, temperature=0)
            if result and len(result.strip()) > 20:
                compressed.append(chunk.model_copy(update={"text": result.strip()}))
            else:
                compressed.append(chunk)
        except Exception:
            compressed.append(chunk)

    return compressed


def _estimate_tokens(text: str) -> int:
    """Rough token estimate."""
    return max(1, len(text) // 4)
