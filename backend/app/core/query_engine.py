"""Pipeline orchestrator — runs the full RAG pipeline with trace logging.

This is the central coordinator: it runs each stage in sequence,
respecting the config toggles, and emits trace events for the UI.
"""

import logging
import time
from typing import Optional
from datetime import datetime

from app.models.query import QueryRequest, QueryResponse, Citation, SubQuery
from app.models.trace import (
    PipelineTrace, QueryRewriteTrace, ScoredChunk
)
from app.core.retriever import hybrid_retrieve
from app.core.reranker import rerank
from app.core.mmr import mmr_filter
from app.core.compressor import compress_context
from app.core.generator import (
    build_grounded_prompt, extract_citations, build_generation_trace
)
from app.core.grounder import check_groundedness
from app.config import pipeline_config

logger = logging.getLogger(__name__)


async def run_pipeline(
    request: QueryRequest,
    llm_router=None,
    trace_callback=None,
    where: Optional[dict] = None,
) -> tuple:
    """Execute the full RAG pipeline.

    Args:
        request: The query request
        llm_router: Multi-provider LLM router
        trace_callback: Optional async callback(stage_name, trace_data)
            for real-time WebSocket updates

    Returns:
        (QueryResponse, PipelineTrace)
    """
    start_time = time.time()

    trace = PipelineTrace(
        query=request.query,
        timestamp=datetime.utcnow().isoformat(),
    )

    query = request.query
    language = request.language

    # Track which stages are enabled
    stages_enabled = []

    # ============================================================
    # Stage 1: Query Rewriting / Decomposition
    # ============================================================
    if pipeline_config.query_rewriting_enabled and llm_router:
        stages_enabled.append("query_rewrite")
        try:
            rewrite_trace = await _query_rewrite(query, llm_router)
            trace.query_rewrite = rewrite_trace
            if rewrite_trace.rewritten_query:
                query = rewrite_trace.rewritten_query

            if trace_callback:
                await trace_callback("query_rewrite", rewrite_trace.model_dump())
        except Exception as e:
            logger.warning(f"Query rewriting failed: {e}")

    # ============================================================
    # Stage 2: Hybrid Retrieval
    # ============================================================
    stages_enabled.append("retrieval")
    try:
        candidates, retrieval_trace = hybrid_retrieve(query, where=where)
        trace.retrieval = retrieval_trace

        if trace_callback:
            await trace_callback("retrieval", retrieval_trace.model_dump())
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        candidates = []

    if not candidates:
        # No results — return early
        response = QueryResponse(
            answer="I cannot find any relevant information in the uploaded documents. Please try uploading documents first or rephrase your question.",
            trace_id=trace.id,
            language=language,
        )
        trace.answer = response.answer
        trace.total_duration_ms = (time.time() - start_time) * 1000
        return response, trace

    # ============================================================
    # Stage 3: Reranking
    # ============================================================
    if pipeline_config.reranking_enabled:
        stages_enabled.append("rerank")
        try:
            candidates, rerank_trace = rerank(query, candidates)
            trace.rerank = rerank_trace

            if trace_callback:
                await trace_callback("rerank", rerank_trace.model_dump())
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")

    # ============================================================
    # Stage 4: MMR Diversity Filter
    # ============================================================
    if pipeline_config.mmr_diversity_enabled:
        stages_enabled.append("diversity")
        try:
            candidates, diversity_trace = mmr_filter(candidates)
            trace.diversity = diversity_trace

            if trace_callback:
                await trace_callback("diversity", diversity_trace.model_dump())
        except Exception as e:
            logger.warning(f"MMR filtering failed: {e}")

    # ============================================================
    # Stage 5: Context Compression
    # ============================================================
    if pipeline_config.context_compression_enabled:
        stages_enabled.append("compression")
        try:
            candidates, compression_trace = compress_context(query, candidates)
            trace.compression = compression_trace

            if trace_callback:
                await trace_callback("compression", compression_trace.model_dump())
        except Exception as e:
            logger.warning(f"Compression failed: {e}")

    # ============================================================
    # Stage 6: Grounded Generation
    # ============================================================
    stages_enabled.append("generation")

    if not llm_router:
        response = QueryResponse(
            answer="No LLM provider configured. Please add at least one API key in Settings.",
            trace_id=trace.id,
            language=language,
        )
        trace.answer = response.answer
        trace.total_duration_ms = (time.time() - start_time) * 1000
        return response, trace

    system_prompt = build_grounded_prompt(query, candidates, language)
    gen_trace = build_generation_trace(
        chunks=candidates,
        system_prompt=system_prompt,
        provider_used="",
        model_used="",
    )

    try:
        answer, provider_used, model_used = await llm_router.generate(
            prompt=system_prompt,
            user_message=request.query,
            max_tokens=pipeline_config.max_output_tokens,
            temperature=pipeline_config.temperature,
        )
        gen_trace.provider_used = provider_used
        gen_trace.model_used = model_used
        gen_trace.completed_at = datetime.utcnow().isoformat()
        trace.generation = gen_trace
        trace.provider_used = provider_used

        if trace_callback:
            await trace_callback("generation", gen_trace.model_dump())

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        answer = f"Generation failed: {str(e)}. Please check your API keys."
        provider_used = "error"
        model_used = ""

    # Extract citations
    citations = extract_citations(answer, candidates)

    # ============================================================
    # Stage 7: Groundedness Check
    # ============================================================
    groundedness_verdicts = []
    if pipeline_config.groundedness_check_enabled:
        stages_enabled.append("groundedness")
        try:
            groundedness_verdicts, groundedness_trace = await check_groundedness(
                answer, citations, candidates, llm_router
            )
            trace.groundedness = groundedness_trace

            if trace_callback:
                await trace_callback("groundedness", groundedness_trace.model_dump())
        except Exception as e:
            logger.warning(f"Groundedness check failed: {e}")

    # ============================================================
    # Build final response
    # ============================================================
    overall_groundedness = (
        trace.groundedness.overall_score
        if trace.groundedness else 1.0
    )

    response = QueryResponse(
        answer=answer,
        citations=citations,
        groundedness=groundedness_verdicts,
        overall_groundedness_score=overall_groundedness,
        provider_used=provider_used,
        trace_id=trace.id,
        language=language,
    )

    trace.answer = answer
    trace.stages_enabled = stages_enabled
    trace.total_duration_ms = round((time.time() - start_time) * 1000, 2)

    logger.info(
        f"Pipeline complete in {trace.total_duration_ms}ms | "
        f"Provider: {provider_used} | "
        f"Citations: {len(citations)} | "
        f"Groundedness: {overall_groundedness:.1%}"
    )

    return response, trace


async def _query_rewrite(query: str, llm_router) -> QueryRewriteTrace:
    """Rewrite vague/conversational queries into explicit search queries."""
    trace = QueryRewriteTrace(
        started_at=datetime.utcnow().isoformat(),
        original_query=query,
    )

    prompt = f"""Rewrite the following user query to be more explicit and search-friendly.
If the query contains multiple parts, decompose it into sub-queries.
Reply with a JSON object:
{{"rewritten": "...", "sub_queries": ["...", "..."], "reasoning": "..."}}

User query: {query}

JSON:"""

    try:
        result, _, _ = await llm_router.generate(
            prompt=prompt,
            user_message=query,
            max_tokens=300,
            temperature=0,
        )

        import json
        import re
        json_match = re.search(r'\{.*\}', result, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            trace.rewritten_query = parsed.get("rewritten", query)
            trace.sub_queries = parsed.get("sub_queries", [])
            trace.reasoning = parsed.get("reasoning")
        else:
            trace.rewritten_query = query

    except Exception as e:
        logger.warning(f"Query rewrite parsing failed: {e}")
        trace.rewritten_query = query

    trace.completed_at = datetime.utcnow().isoformat()
    return trace
