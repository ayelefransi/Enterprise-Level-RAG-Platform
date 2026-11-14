"""Agent runtime: run lifecycle, budgets, cancellation, final response, persistence."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.agents.base import ExecutionContext, RunCancelled
from app.agents.graphs import build_main_graph
from app.agents.registry import AGENT_SPECS, AgentConfig, default_configs
from app.agents.schemas import WORKFLOWS
from app.db.models import (
    AgentConfiguration, AgentExecution, AgentTask, EvaluationResult, ToolExecution, WorkflowEvent, WorkflowRun,
)
from app.db.session import session_scope
from app.services.retrieval import ToolContext
from app.services.security import BudgetExceeded, ExecutionBudget
from app.services.tracing import correlation_id_var, span

logger = logging.getLogger(__name__)
RECURSION_LIMIT = 80


class AgentQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[str] = None
    workflow: Optional[str] = None             # force a workflow (Agent Studio / chat selector)
    collection_ids: List[str] = Field(default_factory=list, max_length=20)
    document_ids: List[str] = Field(default_factory=list, max_length=50)
    model: Optional[str] = None                # override for the generation agent
    provider: Optional[str] = None
    max_total_tokens: int = Field(default=60_000, ge=1000, le=500_000)
    deadline_s: float = Field(default=120.0, ge=5, le=600)


class _Registry:
    """Active runs → their context (for cancellation). Process-local."""

    def __init__(self):
        self.active: Dict[str, ExecutionContext] = {}

    def cancel(self, run_id: str, workspace_id: str) -> bool:
        ctx = self.active.get(run_id)
        if ctx is None or ctx.tctx.workspace_id != workspace_id:
            return False
        ctx.cancel_event.set()
        return True


registry = _Registry()


def load_configs(workspace_id: str) -> Dict[str, AgentConfig]:
    cfgs = default_configs()
    try:
        with session_scope() as s:
            for row in s.scalars(select(AgentConfiguration).where(AgentConfiguration.workspace_id == workspace_id)):
                base = cfgs.get(row.agent_id, AgentConfig()).model_dump()
                params = {**base.get("params", {}), **(row.params or {}).get("params", {})}
                merged = {**base, **{k: v for k, v in (row.params or {}).items() if k != "params"},
                          "enabled": row.enabled, "provider": row.provider, "model": row.model, "params": params}
                cfgs[row.agent_id] = AgentConfig.model_validate(merged)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"agent config load failed, using defaults: {e}")
    return cfgs


def build_final(state: Dict[str, Any]) -> Dict[str, Any]:
    gen = state.get("generation") or {}
    ver = state.get("verification") or {}
    runs = state.get("agent_runs") or []
    answer = gen.get("answer", "")
    unsupported = [c for c in ver.get("claims", []) if c["status"] != "supported"]
    if ver.get("status") in ("failed", "partial") and unsupported:
        answer += ("\n\n> ⚠️ Verification: " + f"{len(unsupported)} statement(s) could not be verified against the "
                   "sources and are flagged below.")
    status = state.get("status") or ("completed" if gen else "failed")
    return {
        "run_id": state.get("run_id"),
        "correlation_id": state.get("correlation_id"),
        "answer": answer,
        "citations": gen.get("citations", []),
        "facts": gen.get("facts", []),
        "inferences": gen.get("inferences", []),
        "insufficient_evidence": gen.get("insufficient_evidence", False),
        "format": gen.get("format", "prose"),
        "generation_method": gen.get("method"),
        "verification": {k: ver.get(k) for k in ("status", "method", "supported", "unsupported", "contradicted",
                                                 "supported_ratio", "citation_errors", "claims", "note")} if ver else None,
        "workflow": state.get("workflow"),
        "routing": state.get("route"),
        "plan": state.get("plan"),
        "comparison": state.get("comparison"),
        "context_stats": state.get("context_stats"),
        "evaluation": state.get("evaluation"),
        "conversation_id": state.get("conversation_id"),
        "status": status,
        "usage": {
            "input_tokens": sum(r.get("input_tokens", 0) for r in runs),
            "output_tokens": sum(r.get("output_tokens", 0) for r in runs),
            "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in runs), 6),
            "llm_agents": sorted({r["agent_id"] for r in runs if r.get("input_tokens")}),
            "usage_estimated": any(r.get("usage_estimated") for r in runs),
        },
        "errors": state.get("errors", []),
    }


class AgentRuntime:
    def __init__(self, router=None, persist: bool = True):
        if router is None:
            from app.providers.router import llm_router
            router = llm_router
        self.router = router
        self.persist = persist

    async def run(self, req: AgentQueryRequest, tctx: ToolContext, correlation_id: Optional[str] = None,
                  event_sink: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
                  token_sink: Optional[Callable[[str], Awaitable[None]]] = None,
                  run_id: Optional[str] = None) -> Dict[str, Any]:
        if req.workflow and req.workflow not in WORKFLOWS:
            raise ValueError(f"unknown workflow '{req.workflow}'")
        run_id = run_id or str(uuid.uuid4())
        corr = correlation_id or uuid.uuid4().hex
        token = correlation_id_var.set(corr)
        configs = await asyncio.to_thread(load_configs, tctx.workspace_id)
        budget = ExecutionBudget(max_total_tokens=req.max_total_tokens, deadline_s=req.deadline_s)
        ctx = ExecutionContext(run_id=run_id, correlation_id=corr, tctx=tctx, router=self.router, configs=configs,
                               budget=budget, event_sink=event_sink, token_sink=token_sink,
                               model_override=req.model, provider_override=req.provider)
        registry.active[run_id] = ctx
        t0 = time.perf_counter()
        conversation_id = req.conversation_id
        if conversation_id:
            from app.services.memory import ensure_conversation
            conversation_id = await asyncio.to_thread(ensure_conversation, tctx, conversation_id, req.query)
        state: Dict[str, Any] = {
            "run_id": run_id, "correlation_id": corr, "organization_id": tctx.organization_id,
            "workspace_id": tctx.workspace_id, "user_id": tctx.user_id, "role": tctx.role,
            "conversation_id": conversation_id, "query": req.query, "history": [],
            "collection_ids": list(tctx.collection_ids), "document_ids": list(tctx.document_ids),
            "requested_workflow": req.workflow, "iteration": 0, "research_iteration": 0,
            "corrective_attempts": 0, "generation_attempts": 0,
        }
        if self.persist:
            await asyncio.to_thread(self._create_run, run_id, corr, tctx, req, conversation_id)
        await ctx.emit("run_started", None, query=req.query, workflow_requested=req.workflow)
        last: Dict[str, Any] = dict(state)
        status = "completed"
        error = None
        try:
            with span("workflow.run", {"run_id": run_id, "workspace_id": tctx.workspace_id}):
                graph = build_main_graph()
                async for snapshot in graph.astream(state, {"configurable": {"exec": ctx},
                                                            "recursion_limit": RECURSION_LIMIT},
                                                    stream_mode="values"):
                    last = snapshot
            final = last.get("final") or build_final(last)
            status = final.get("status", "completed")
        except RunCancelled:
            status, error = "cancelled", "cancelled by user"
        except BudgetExceeded as e:
            status, error = "budget_exceeded", str(e)
        except asyncio.CancelledError:
            status, error = "cancelled", "client disconnected"
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("workflow failed")
            status, error = "failed", f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            registry.active.pop(run_id, None)
            correlation_id_var.reset(token)
            if status in ("cancelled", "budget_exceeded", "failed"):
                final = build_final({**last, "status": status})
                if not final["answer"]:
                    final["answer"] = {"cancelled": "The run was cancelled before an answer was produced.",
                                       "budget_exceeded": f"Stopped: {error}. Partial results are in the trace.",
                                       "failed": "The workflow failed; see the execution trace."}[status]
                final["errors"] = final.get("errors", []) + [{"error": error, "status": status}]
            final["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            final["budget"] = budget.snapshot()
            await ctx.emit("run_completed", None, status=status, latency_ms=final["latency_ms"])
            if self.persist:
                try:
                    await asyncio.to_thread(self._persist, ctx, last, final, status, error)
                except Exception:  # noqa: BLE001
                    logger.exception("failed to persist run")
        final["agent_runs"] = last.get("agent_runs", [])
        final["tool_calls"] = last.get("tool_calls", [])
        final["events"] = ctx.events
        return final

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def _create_run(run_id, corr, tctx: ToolContext, req: AgentQueryRequest, conversation_id):
        with session_scope() as s:
            s.add(WorkflowRun(id=run_id, correlation_id=corr, workspace_id=tctx.workspace_id, user_id=tctx.user_id,
                              conversation_id=conversation_id, query=req.query, status="running",
                              workflow=req.workflow or ""))

    @staticmethod
    def _persist(ctx: ExecutionContext, state: Dict[str, Any], final: Dict[str, Any], status: str,
                 error: Optional[str]):
        def ts(v):
            try:
                return datetime.fromisoformat(v) if v else None
            except ValueError:
                return None
        runs = state.get("agent_runs", [])
        with session_scope() as s:
            run = s.get(WorkflowRun, ctx.run_id)
            if run is None:
                return
            run.status = status
            run.workflow = state.get("workflow") or run.workflow
            run.routing = state.get("route") or {}
            run.answer = final.get("answer", "")
            run.final = {k: v for k, v in final.items() if k not in ("agent_runs", "tool_calls", "events")}
            run.verification_status = (final.get("verification") or {}).get("status") or ""
            run.input_tokens = final["usage"]["input_tokens"]
            run.output_tokens = final["usage"]["output_tokens"]
            run.cost_usd = final["usage"]["cost_usd"]
            run.latency_ms = final.get("latency_ms", 0.0)
            run.error = error
            run.finished_at = datetime.now(timezone.utc)
            for r in runs:
                s.add(AgentExecution(
                    id=r["exec_id"], run_id=ctx.run_id, agent_id=r["agent_id"], sequence=r.get("sequence", 0),
                    status=r["status"], parallel_group=r.get("parallel_group"),
                    activation_reason=r.get("activation_reason", ""), decision_summary=r.get("decision_summary", ""),
                    input={"node": r.get("node"), **(r.get("input") or {})}, output=r.get("output") or {},
                    provider=r.get("provider"), model=r.get("model"), method=r.get("method"),
                    input_tokens=r.get("input_tokens", 0), output_tokens=r.get("output_tokens", 0),
                    cost_usd=r.get("cost_usd", 0.0), latency_ms=r.get("latency_ms", 0.0), retries=r.get("retries", 0),
                    error=r.get("error"), started_at=ts(r.get("started_at")), finished_at=ts(r.get("finished_at"))))
            for t in state.get("tool_calls", []):
                s.add(ToolExecution(run_id=ctx.run_id, agent_execution_id=t.get("exec_id"), agent_id=t["agent_id"], tool=t["tool"], status=t["status"],
                                    args=t.get("args") or {}, result_summary=t.get("result_summary") or {},
                                    latency_ms=t.get("latency_ms", 0.0), retries=t.get("retries", 0),
                                    error=t.get("error")))
            task_status = state.get("task_status") or {}
            task_results = state.get("task_results") or {}
            for t in (state.get("plan") or {}).get("tasks", []):
                s.add(AgentTask(run_id=ctx.run_id, task_key=t["id"], description=t["description"], kind=t["kind"],
                                depends_on=t.get("depends_on", []), status=task_status.get(t["id"], "pending"),
                                result=task_results.get(t["id"], {})))
            for ev in ctx.events:
                s.add(WorkflowEvent(run_id=ctx.run_id, seq=ev["seq"], type=ev["type"], agent_id=ev.get("agent_id"),
                                    payload=ev.get("payload") or {}, ts=ts(ev["ts"])))
            if final.get("evaluation"):
                s.add(EvaluationResult(workflow_run_id=ctx.run_id, workspace_id=ctx.tctx.workspace_id, kind="online",
                                       metrics=final["evaluation"]))


def agent_catalog() -> List[Dict[str, Any]]:
    return [s.model_dump() for s in AGENT_SPECS.values()]
