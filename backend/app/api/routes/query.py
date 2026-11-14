"""Query API route — runs the full RAG pipeline."""

import logging
from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import RequestContext, get_context
from app.db.models import PipelineTraceRecord
from app.db.session import session_scope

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
async def query(request: QueryRequest, ctx: RequestContext = Depends(get_context)):
    """Run a query through the legacy linear RAG pipeline (kept for compatibility)."""
    logger.info(f"Query: {request.query[:100]}...")

    try:
        response, trace = await run_pipeline(
            request=request,
            llm_router=llm_router,
            where={"workspace_id": ctx.workspace_id},
        )
        try:
            with session_scope() as s:
                s.add(PipelineTraceRecord(id=trace.id, workspace_id=ctx.workspace_id, query=request.query,
                                          trace=trace.model_dump(mode="json")))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"trace persistence failed: {e}")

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
async def get_trace(trace_id: str, ctx: RequestContext = Depends(get_context)):
    """Get a specific pipeline trace."""
    with session_scope() as s:
        rec = s.get(PipelineTraceRecord, trace_id)
        if rec is None or rec.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=404, detail="Trace not found")
        return rec.trace


@router.get("/traces/recent")
async def get_recent_traces(ctx: RequestContext = Depends(get_context)):
    """Recent legacy pipeline traces for this workspace."""
    from sqlalchemy import select
    with session_scope() as s:
        rows = s.scalars(select(PipelineTraceRecord).where(PipelineTraceRecord.workspace_id == ctx.workspace_id)
                         .order_by(PipelineTraceRecord.created_at.desc()).limit(20)).all()
        return [{"id": r.id, "query": r.query, "timestamp": r.trace.get("timestamp"),
                 "duration_ms": r.trace.get("total_duration_ms"), "provider": r.trace.get("provider_used")}
                for r in rows]
