"""Multi-agent API: query (sync + SSE streaming), runs, cancellation, agent config, feedback."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.agents.graphs import graph_topology
from app.agents.registry import AGENT_SPECS, AgentConfig, default_configs
from app.agents.runtime import AgentQueryRequest, AgentRuntime, load_configs, registry
from app.agents.tools import tool_catalog
from app.api.deps import RequestContext, get_context, require_role
from app.db.models import (
    AgentConfiguration, AgentExecution, AgentTask, ToolExecution, UserFeedback, WorkflowEvent, WorkflowRun,
)
from app.db.session import session_scope
from app.services.retrieval import ToolContext

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agents", tags=["agents"])
_runtime: Optional[AgentRuntime] = None


def get_runtime() -> AgentRuntime:
    global _runtime
    if _runtime is None:
        _runtime = AgentRuntime()
    return _runtime


def set_runtime(rt: AgentRuntime) -> None:   # tests inject a runtime with a mocked router
    global _runtime
    _runtime = rt


def tool_context(ctx: RequestContext, req: AgentQueryRequest, run_id: str = "") -> ToolContext:
    return ToolContext(ctx.organization_id, ctx.workspace_id, ctx.user_id, ctx.role,
                       tuple(req.collection_ids), tuple(req.document_ids), run_id)


@router.post("/query")
async def query(req: AgentQueryRequest, ctx: RequestContext = Depends(get_context)):
    run_id = str(uuid.uuid4())
    try:
        final = await get_runtime().run(req, tool_context(ctx, req, run_id), ctx.correlation_id, run_id=run_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    return JSONResponse(json.loads(json.dumps(final, default=str)),
                        headers={"X-Correlation-ID": ctx.correlation_id, "X-Run-ID": run_id})


@router.post("/query/stream")
async def query_stream(req: AgentQueryRequest, request: Request, ctx: RequestContext = Depends(get_context)):
    """Server-sent events: `event: agent` (execution events), `event: token`, `event: final`."""
    run_id = str(uuid.uuid4())
    queue: asyncio.Queue = asyncio.Queue()

    async def on_event(ev):
        await queue.put(("agent", ev))

    async def on_token(delta):
        await queue.put(("token", {"delta": delta}))

    async def runner():
        try:
            final = await get_runtime().run(req, tool_context(ctx, req, run_id), ctx.correlation_id,
                                            event_sink=on_event, token_sink=on_token, run_id=run_id)
            await queue.put(("final", final))
        except Exception as e:  # noqa: BLE001
            await queue.put(("error", {"detail": str(e)[:500]}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())

    async def gen():
        yield f"event: meta\ndata: {json.dumps({'run_id': run_id, 'correlation_id': ctx.correlation_id})}\n\n"
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                kind, data = item
                yield f"event: {kind}\ndata: {json.dumps(data, default=str)}\n\n"
        except asyncio.CancelledError:
            registry.cancel(run_id, ctx.workspace_id)
            task.cancel()
            raise

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Correlation-ID": ctx.correlation_id, "X-Run-ID": run_id,
                                      "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, ctx: RequestContext = Depends(get_context)):
    ok = registry.cancel(run_id, ctx.workspace_id)
    if not ok:
        raise HTTPException(status_code=404, detail="No active run with this id in your workspace")
    return {"cancelled": True}


def d(obj) -> Dict[str, Any]:
    """ORM row → JSON-safe dict."""
    out = {}
    for attr in obj.__mapper__.column_attrs:
        v = getattr(obj, attr.key)
        out[attr.key] = v.isoformat() if hasattr(v, "isoformat") else v
    return out


def _run_or_404(s, ctx: RequestContext, run_id: str) -> WorkflowRun:
    run = s.get(WorkflowRun, run_id)
    if run is None or run.workspace_id != ctx.workspace_id:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/runs")
async def list_runs(limit: int = 50, workflow: Optional[str] = None, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        q = select(WorkflowRun).where(WorkflowRun.workspace_id == ctx.workspace_id)
        if workflow:
            q = q.where(WorkflowRun.workflow == workflow)
        rows = s.scalars(q.order_by(WorkflowRun.created_at.desc()).limit(min(limit, 200))).all()
        return [{"id": r.id, "correlation_id": r.correlation_id, "query": r.query, "workflow": r.workflow,
                 "status": r.status, "verification_status": r.verification_status, "latency_ms": r.latency_ms,
                 "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "cost_usd": r.cost_usd,
                 "created_at": r.created_at.isoformat()} for r in rows]


@router.get("/runs/{run_id}")
async def get_run(run_id: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        run = _run_or_404(s, ctx, run_id)
        execs = s.scalars(select(AgentExecution).where(AgentExecution.run_id == run_id)
                          .order_by(AgentExecution.sequence)).all()
        tools = s.scalars(select(ToolExecution).where(ToolExecution.run_id == run_id)
                          .order_by(ToolExecution.created_at)).all()
        events = s.scalars(select(WorkflowEvent).where(WorkflowEvent.run_id == run_id)
                           .order_by(WorkflowEvent.seq)).all()
        tasks = s.scalars(select(AgentTask).where(AgentTask.run_id == run_id)).all()

        agent_runs = [{**d(e), "exec_id": e.id, "node": (e.input or {}).get("node")} for e in execs]
        tool_calls = [{**d(t), "exec_id": t.agent_execution_id} for t in tools]
        ev = [{**d(e), "payload": e.payload} for e in events]
        final = {**(run.final or {}), "run_id": run.id, "correlation_id": run.correlation_id,
                 "status": run.status, "agent_runs": agent_runs, "tool_calls": tool_calls, "events": ev}
        final.setdefault("usage", {"input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
                                   "cost_usd": run.cost_usd, "usage_estimated": False})
        final.setdefault("latency_ms", run.latency_ms)
        final.setdefault("citations", [])
        final.setdefault("answer", run.answer)
        return {"run": d(run), "agent_runs": agent_runs, "tool_calls": tool_calls, "events": ev,
                "tasks": [d(t) for t in tasks], "final": final}


class FeedbackIn(BaseModel):
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=2000)


@router.post("/runs/{run_id}/feedback")
async def feedback(run_id: str, body: FeedbackIn, ctx: RequestContext = Depends(get_context)):
    if body.rating == 0:
        raise HTTPException(status_code=422, detail="rating must be -1 or 1")
    with session_scope() as s:
        _run_or_404(s, ctx, run_id)
        s.add(UserFeedback(workspace_id=ctx.workspace_id, user_id=ctx.user_id, run_id=run_id, rating=body.rating,
                           comment=body.comment))
    return {"recorded": True}


@router.get("")
async def list_agents(ctx: RequestContext = Depends(get_context)):
    cfgs = load_configs(ctx.workspace_id)
    with session_scope() as s:
        stats = s.execute(
            select(AgentExecution.agent_id, func.count(), func.avg(AgentExecution.latency_ms),
                   func.sum(AgentExecution.input_tokens + AgentExecution.output_tokens),
                   func.sum(AgentExecution.cost_usd))
            .join(WorkflowRun, WorkflowRun.id == AgentExecution.run_id)
            .where(WorkflowRun.workspace_id == ctx.workspace_id).group_by(AgentExecution.agent_id)).all()
        failures = dict(s.execute(
            select(AgentExecution.agent_id, func.count()).join(WorkflowRun, WorkflowRun.id == AgentExecution.run_id)
            .where(WorkflowRun.workspace_id == ctx.workspace_id,
                   AgentExecution.status.in_(["failed", "timeout", "fallback"]))
            .group_by(AgentExecution.agent_id)).all())
    by_agent = {a: {"executions": n, "avg_latency_ms": round(lat or 0, 1), "tokens": int(tok or 0),
                    "cost_usd": round(cost or 0, 6)} for a, n, lat, tok, cost in stats}
    out = []
    for aid, spec in AGENT_SPECS.items():
        h = by_agent.get(aid, {"executions": 0, "avg_latency_ms": 0, "tokens": 0, "cost_usd": 0})
        n = h["executions"]
        fail = failures.get(aid, 0)
        h["failure_or_fallback_rate"] = round(fail / n, 3) if n else None
        h["health"] = "unused" if not n else ("degraded" if fail / n > 0.2 else "healthy")
        out.append({**spec.model_dump(), "config": cfgs[aid].model_dump(), "stats": h})
    return out


@router.put("/{agent_id}/config")
async def update_agent_config(agent_id: str, body: AgentConfig, ctx: RequestContext = Depends(require_role("admin"))):
    spec = AGENT_SPECS.get(agent_id)
    if spec is None:
        raise HTTPException(status_code=404, detail="Unknown agent")
    if not body.enabled and not spec.optional:
        raise HTTPException(status_code=422, detail=f"'{agent_id}' is required and cannot be disabled")
    if body.tools is not None and not set(body.tools) <= set(spec.tools):
        raise HTTPException(status_code=422, detail=f"tools must be a subset of {spec.tools}")
    with session_scope() as s:
        row = s.scalar(select(AgentConfiguration).where(AgentConfiguration.workspace_id == ctx.workspace_id,
                                                        AgentConfiguration.agent_id == agent_id))
        if row is None:
            row = AgentConfiguration(workspace_id=ctx.workspace_id, agent_id=agent_id)
            s.add(row)
        row.enabled, row.provider, row.model = body.enabled, body.provider, body.model
        row.params = body.model_dump(exclude={"enabled", "provider", "model"})
    from app.api.routes.documents import audit
    audit(ctx, "agent.config", "agent", agent_id, **body.model_dump())
    return {"updated": True, "config": load_configs(ctx.workspace_id)[agent_id].model_dump()}


@router.delete("/{agent_id}/config")
async def reset_agent_config(agent_id: str, ctx: RequestContext = Depends(require_role("admin"))):
    with session_scope() as s:
        row = s.scalar(select(AgentConfiguration).where(AgentConfiguration.workspace_id == ctx.workspace_id,
                                                        AgentConfiguration.agent_id == agent_id))
        if row:
            s.delete(row)
    return {"reset": True, "config": default_configs().get(agent_id, AgentConfig()).model_dump()}


@router.get("/meta/tools")
async def tools(_: RequestContext = Depends(get_context)) -> List[Dict[str, Any]]:
    return tool_catalog()


@router.get("/meta/workflows")
async def workflows(_: RequestContext = Depends(get_context)):
    return graph_topology()
