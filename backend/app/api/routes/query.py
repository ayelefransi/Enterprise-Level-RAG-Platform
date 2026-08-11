"""Query API route — runs the full RAG pipeline."""

import logging
from fastapi import APIRouter, HTTPException

from app.models.query import QueryRequest, QueryResponse
from app.models.trace import PipelineTrace
from app.core.query_engine import run_pipeline
from app.providers.router import llm_router

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/query", tags=["query"])

# Store recent traces for the UI
_traces: dict = {}  # trace_id -> PipelineTrace
MAX_TRACES = 50


@router.post("/", response_model=dict)
async def query(request: QueryRequest):
    """Run a query through the full RAG pipeline."""
    logger.info(f"Query: {request.query[:100]}...")

    try:
        response, trace = await run_pipeline(
            request=request,
            llm_router=llm_router,
        )

        # Store trace
        _traces[trace.id] = trace
        if len(_traces) > MAX_TRACES:
            oldest_key = next(iter(_traces))
            del _traces[oldest_key]

        return {
            "response": response.model_dump(),
            "trace": trace.model_dump(),
        }

    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trace/{trace_id}")
async def get_trace(trace_id: str):
    """Get a specific pipeline trace."""
    if trace_id not in _traces:
        raise HTTPException(status_code=404, detail="Trace not found")
    return _traces[trace_id].model_dump()


@router.get("/traces/recent")
async def get_recent_traces():
    """Get recent pipeline traces for the eval dashboard."""
    return [
        {"id": t.id, "query": t.query, "timestamp": t.timestamp,
         "duration_ms": t.total_duration_ms, "provider": t.provider_used}
        for t in list(_traces.values())[-20:]
    ]
