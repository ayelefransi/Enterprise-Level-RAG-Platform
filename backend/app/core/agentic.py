"""Agentic multi-hop retrieval.

For complex questions requiring information from multiple documents/sections,
runs an iterative retrieve → assess → re-query loop.
Capped at max_hops (default 3) with visible reasoning trace.
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime

from app.models.trace import ScoredChunk
from app.core.retriever import hybrid_retrieve
from app.core.reranker import rerank
from app.config import pipeline_config

logger = logging.getLogger(__name__)


async def agentic_retrieve(
    query: str,
    llm_router,
    max_hops: Optional[int] = None,
) -> tuple:
    """Run multi-hop agentic retrieval.

    Args:
        query: Original user query
        llm_router: LLM provider for reasoning
        max_hops: Maximum iterations (default from config)

    Returns:
        (all_chunks, hop_traces)
    """
    max_hops = max_hops or pipeline_config.max_agentic_hops
    all_chunks: List[ScoredChunk] = []
    hop_traces: List[Dict[str, Any]] = []
    seen_chunk_ids = set()

    current_query = query

    for hop in range(max_hops):
        hop_start = datetime.utcnow().isoformat()
        logger.info(f"Agentic hop {hop + 1}/{max_hops}: '{current_query}'")

        # Retrieve for current query
        candidates, retrieval_trace = hybrid_retrieve(current_query)

        # Optional reranking
        if pipeline_config.reranking_enabled and candidates:
            candidates, _ = rerank(current_query, candidates)

        # Add new chunks (avoid duplicates)
        new_chunks = []
        for chunk in candidates:
            if chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk.chunk_id)
                new_chunks.append(chunk)
                all_chunks.append(chunk)

        # Assess sufficiency
        context_preview = "\n".join(c.text[:200] for c in all_chunks[:10])
        assessment = await _assess_sufficiency(
            query, current_query, context_preview, llm_router
        )

        hop_traces.append({
            "hop": hop + 1,
            "query": current_query,
            "new_chunks_found": len(new_chunks),
            "total_chunks": len(all_chunks),
            "assessment": assessment,
            "started_at": hop_start,
            "completed_at": datetime.utcnow().isoformat(),
        })

        # Check if we have enough
        if assessment.get("sufficient", True):
            logger.info(f"Agentic retrieval sufficient after {hop + 1} hops")
            break

        # Generate follow-up query
        follow_up = assessment.get("follow_up_query")
        if follow_up and follow_up != current_query:
            current_query = follow_up
        else:
            break

    logger.info(f"Agentic retrieval complete: {len(all_chunks)} total chunks, {len(hop_traces)} hops")
    return all_chunks, hop_traces


async def _assess_sufficiency(
    original_query: str,
    current_query: str,
    context_preview: str,
    llm_router,
) -> Dict[str, Any]:
    """Ask LLM whether the retrieved context is sufficient to answer the query."""
    prompt = f"""Given the original question and the retrieved context, determine:
1. Is the context SUFFICIENT to answer the question? (true/false)
2. If not, what follow-up query would help find the missing information?

Reply with JSON: {{"sufficient": true/false, "reason": "...", "follow_up_query": "..."}}

Original question: {original_query}
Current search: {current_query}

Retrieved context (preview):
{context_preview[:2000]}

JSON:"""

    try:
        result, _, _ = await llm_router.generate(
            prompt=prompt,
            user_message=original_query,
            max_tokens=200,
            temperature=0,
        )

        import json
        import re
        json_match = re.search(r'\{.*\}', result, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except Exception as e:
        logger.warning(f"Sufficiency assessment failed: {e}")

    return {"sufficient": True, "reason": "Assessment failed, proceeding with available context"}
