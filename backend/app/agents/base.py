"""Execution context and the agent-node wrapper.

``ExecutionContext`` holds per-run services (LLM router, configs, budget,
cancellation flag, event sink). It travels in LangGraph's
``config["configurable"]["exec"]`` — never in state.

``agent_node`` wraps an agent function with: cancellation and budget checks,
enable/disable handling, timeout, error → fallback handling, OpenTelemetry
span, token/cost accounting, structured I/O summaries and execution events.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from langchain_core.runnables import RunnableConfig

from app.agents.llm import AgentLLM, MalformedOutputError
from app.agents.registry import AGENT_SPECS, NODE_AGENT, AgentConfig
from app.agents.tools import ToolExecutor
from app.services.retrieval import ToolContext
from app.services.security import BudgetExceeded, ExecutionBudget
from app.services.tracing import span

logger = logging.getLogger(__name__)


class RunCancelled(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def summarize(value: Any, depth: int = 0) -> Any:
    """Bounded, JSON-safe view of structured data for the Execution Explorer."""
    if depth > 4:
        return "…"
    if isinstance(value, str):
        return value if len(value) <= 400 else value[:400] + "…"
    if isinstance(value, dict):
        return {k: summarize(v, depth + 1) for k, v in list(value.items())[:25]}
    if isinstance(value, (list, tuple)):
        items = [summarize(v, depth + 1) for v in list(value)[:12]]
        if len(value) > 12:
            items.append(f"… +{len(value) - 12} more")
        return items
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:200]


class ExecutionContext:
    def __init__(self, *, run_id: str, correlation_id: str, tctx: ToolContext, router,
                 configs: Dict[str, AgentConfig], budget: Optional[ExecutionBudget] = None,
                 event_sink: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
                 token_sink: Optional[Callable[[str], Awaitable[None]]] = None,
                 model_override: Optional[str] = None, provider_override: Optional[str] = None):
        self.run_id = run_id
        self.correlation_id = correlation_id
        self.tctx = tctx
        self.router = router
        self.configs = configs
        self.budget = budget or ExecutionBudget()
        self.event_sink = event_sink
        self.token_sink = token_sink
        self.model_override = model_override
        self.provider_override = provider_override
        self.cancel_event = asyncio.Event()
        self.events: List[Dict[str, Any]] = []
        self._seq = 0
        self._agent_seq = 0

    def config(self, agent_id: str) -> AgentConfig:
        return self.configs.get(agent_id) or AgentConfig()

    def next_agent_seq(self) -> int:
        self._agent_seq += 1
        return self._agent_seq

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise RunCancelled("run cancelled by user")

    async def emit(self, type_: str, agent_id: Optional[str] = None, **payload) -> None:
        self._seq += 1
        ev = {"seq": self._seq, "type": type_, "agent_id": agent_id, "ts": _now(), "run_id": self.run_id,
              "payload": summarize(payload)}
        self.events.append(ev)
        if self.event_sink:
            try:
                await self.event_sink(ev)
            except Exception:  # noqa: BLE001 — a dropped client must not fail the run
                pass


class AgentScope:
    """What an agent function gets: its config, LLM handle, tool executor, and a place for notes."""

    def __init__(self, ctx: ExecutionContext, agent_id: str, node: str, exec_id: str):
        self.ctx = ctx
        self.agent_id = agent_id
        self.node = node
        self.exec_id = exec_id
        self.cfg = ctx.config(agent_id)
        spec = AGENT_SPECS[agent_id]
        allowed = spec.tools if self.cfg.tools is None else [t for t in spec.tools if t in self.cfg.tools]
        self.llm = AgentLLM(ctx.router, agent_id, self.cfg, ctx.budget,
                            model_override=ctx.model_override if agent_id == "generation" else None,
                            provider_override=ctx.provider_override if agent_id == "generation" else None)
        self.tools = ToolExecutor(agent_id, allowed, ctx.tctx, exec_id, ctx.budget.remaining_s)
        self.decision = ""
        self.method: Optional[str] = None
        self.status_override: Optional[str] = None

    def param(self, key: str, default: Any) -> Any:
        return self.cfg.params.get(key, default)

    async def tool(self, name: str, **args) -> Any:
        self.ctx.check_cancelled()
        result = await self.tools.call(name, **args)
        await self.ctx.emit("tool_call", self.agent_id, tool=name, node=self.node,
                            status=self.tools.records[-1]["status"],
                            latency_ms=self.tools.records[-1]["latency_ms"])
        return result


AgentFn = Callable[[Dict[str, Any], AgentScope], Awaitable[Dict[str, Any]]]


def agent_node(node: str, *, inputs: List[str], outputs: List[str],
               on_skip: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
               on_error: Optional[Callable[[Dict[str, Any], Exception], Dict[str, Any]]] = None,
               reason: Optional[Callable[[Dict[str, Any]], str]] = None):
    """Decorator turning ``async fn(state, scope) -> update`` into a LangGraph node."""
    agent_id = NODE_AGENT[node]
    spec = AGENT_SPECS[agent_id]

    def deco(fn: AgentFn):
        # no functools.wraps: LangGraph inspects the signature for a RunnableConfig parameter
        async def node_fn(state: Dict[str, Any], config: RunnableConfig) -> Dict[str, Any]:
            ctx: ExecutionContext = config["configurable"]["exec"]
            ctx.check_cancelled()
            exec_id = uuid.uuid4().hex[:16]
            group = state.get("parallel_group")
            activation = reason(state) if reason else ""
            started, t0 = _now(), time.perf_counter()
            in_view = summarize({k: state.get(k) for k in inputs if k in state})
            cfg = ctx.config(agent_id)
            record: Dict[str, Any] = {
                "exec_id": exec_id, "agent_id": agent_id, "node": node, "sequence": ctx.next_agent_seq(),
                "parallel_group": group, "activation_reason": activation, "input": in_view,
                "started_at": started, "tools": [],
            }

            if not cfg.enabled and spec.optional:
                update = on_skip(state) if on_skip else {}
                record.update(status="skipped", decision_summary="Disabled in Agent Studio", output={},
                              finished_at=_now(), latency_ms=0.0)
                await ctx.emit("agent_skipped", agent_id, node=node, reason="disabled")
                return {**update, "agent_runs": [record]}

            ctx.budget.before_agent(agent_id)
            scope = AgentScope(ctx, agent_id, node, exec_id)
            await ctx.emit("agent_started", agent_id, node=node, exec_id=exec_id, parallel_group=group,
                           reason=activation)
            status, error = "completed", None
            timeout = cfg.timeout_s or spec.timeout_s
            with span(f"agent.{agent_id}", {"node": node, "run_id": ctx.run_id, "parallel_group": group}):
                try:
                    update = await asyncio.wait_for(fn(state, scope), timeout=max(1.0, min(
                        timeout, ctx.budget.remaining_s() + 1)))
                except (RunCancelled, BudgetExceeded):
                    raise
                except asyncio.TimeoutError as e:
                    status, error = "timeout", f"timed out after {timeout:.0f}s"
                    update = on_error(state, e) if on_error else {}
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001
                    kind = "malformed_output" if isinstance(e, MalformedOutputError) else type(e).__name__
                    status, error = "fallback" if on_error else "failed", f"{kind}: {str(e)[:300]}"
                    logger.warning(f"[{ctx.correlation_id}] agent {agent_id}/{node} error: {error}")
                    if on_error is None:
                        raise
                    update = on_error(state, e)
            if scope.status_override and status == "completed":
                status = scope.status_override
            usage = scope.llm.usage()
            record.update(
                status=status, error=error, decision_summary=scope.decision, method=scope.method,
                output=summarize({k: update.get(k) for k in outputs if k in update}),
                tools=[r["tool"] for r in scope.tools.records], provider=usage["provider"], model=usage["model"],
                input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                cost_usd=usage["cost_usd"], retries=usage["retries"] + sum(r["retries"] for r in scope.tools.records),
                usage_estimated=usage["usage_estimated"], unpriced=usage["unpriced"],
                cache_hits=usage["cache_hits"], finished_at=_now(),
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            await ctx.emit("agent_completed", agent_id, node=node, exec_id=exec_id, status=status, error=error,
                           decision=scope.decision, latency_ms=record["latency_ms"],
                           tokens=usage["input_tokens"] + usage["output_tokens"], parallel_group=group)
            errors = [{"agent_id": agent_id, "node": node, "error": error, "status": status}] if error else []
            return {**update, "agent_runs": [record], "tool_calls": scope.tools.records, "errors": errors}

        node_fn.__name__ = fn.__name__
        node_fn.__doc__ = fn.__doc__
        node_fn.agent_id = agent_id  # type: ignore[attr-defined]
        return node_fn
    return deco
