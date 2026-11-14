"""Supervisor Agent: routing, review of verification results, termination."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.agents.base import AgentScope, agent_node
from app.agents.registry import AGENT_SPECS
from app.agents.schemas import WORKFLOWS, ReviewDecision, RoutingDecision
from app.services.retrieval import accessible_documents

WORKFLOW_AGENTS: Dict[str, List[str]] = {
    "simple": ["query_understanding", "retrieval", "reranking", "context_optimizer", "generation", "verification"],
    "complex_research": ["query_understanding", "planner", "research", "retrieval", "reranking",
                         "context_optimizer", "generation", "verification"],
    "corrective": ["query_understanding", "retrieval", "research", "reranking", "context_optimizer",
                   "generation", "verification"],
    "comparative": ["query_understanding", "planner", "research", "retrieval", "reranking",
                    "context_optimizer", "generation", "verification"],
    "conversational": ["memory", "query_understanding", "retrieval", "reranking", "context_optimizer",
                       "generation", "verification"],
    "multi_hop": ["query_understanding", "planner", "retrieval", "research", "reranking", "context_optimizer",
                  "generation", "verification"],
}

WHY_SKIPPED = {
    "planner": "single-step question; no decomposition needed",
    "research": "no multi-step investigation required",
    "memory": "no conversation context needed beyond loading",
    "reranking": "disabled", "context_optimizer": "disabled",
}


def route_policy(u: Dict[str, Any], has_docs: bool, requested: str | None) -> RoutingDecision:
    cat, cx = u.get("category"), u.get("complexity")
    if requested and requested in WORKFLOWS:
        wf, reason, override = requested, f"workflow '{requested}' selected by the user", True
    else:
        override = False
        if not has_docs:
            return RoutingDecision(workflow="none", action="insufficient",
                                   reason="No accessible documents in the selected scope — nothing to ground an answer on")
        if cat == "chitchat":
            return RoutingDecision(workflow="none", action="direct", reason="Greeting/meta question; no retrieval needed")
        if u.get("is_ambiguous") and u.get("clarification_question"):
            return RoutingDecision(workflow="none", action="clarify", reason="Query is ambiguous; asking the user")
        if cat == "out_of_scope":
            return RoutingDecision(workflow="none", action="insufficient", reason="Question is outside the knowledge base")
        if cat == "comparative":
            wf, reason = "comparative", "comparison across sources → parallel per-document retrieval + comparison"
        elif cat == "multi_hop" or u.get("required_evidence") == "cross_reference":
            wf, reason = "multi_hop", "answer requires chaining facts → hop-by-hop retrieval"
        elif u.get("is_follow_up"):
            wf, reason = "conversational", "follow-up question → memory-aware contextual retrieval"
        elif cx == "high" or cat == "analytical":
            wf, reason = "complex_research", "complex analytical question → planning + parallel research"
        elif cx == "medium" or cat == "procedural":
            wf, reason = "corrective", "medium complexity → retrieval with context grading and re-query"
        else:
            wf, reason = "simple", "simple factual question → single retrieval pass"
    planned = WORKFLOW_AGENTS[wf]
    skipped = {a: WHY_SKIPPED.get(a, f"not part of the '{wf}' workflow")
               for a in AGENT_SPECS if a not in planned and a not in ("supervisor", "evaluation", "memory")}
    return RoutingDecision(workflow=wf, reason=reason, agents_planned=planned, agents_skipped=skipped,
                           overridden_by_user=override)


@agent_node("dispatch", inputs=["understanding", "requested_workflow"], outputs=["route", "workflow"],
            reason=lambda s: "route the classified query")
async def dispatch(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    docs = await asyncio.to_thread(accessible_documents, scope.ctx.tctx)
    has_docs = any(d["status"] == "indexed" for d in docs.values())
    decision = route_policy(state["understanding"], has_docs, state.get("requested_workflow"))
    for agent, cfg in scope.ctx.configs.items():
        if not cfg.enabled and agent in decision.agents_planned and AGENT_SPECS[agent].optional:
            decision.agents_planned.remove(agent)
            decision.agents_skipped[agent] = "disabled in Agent Studio"
    scope.method = "policy"
    scope.decision = f"{decision.action}: {decision.workflow} — {decision.reason}"
    await scope.ctx.emit("routing_decision", "supervisor", **decision.model_dump())
    return {"route": decision.model_dump(), "workflow": decision.workflow}


def review_policy(state: Dict[str, Any], max_iterations: int, max_research: int) -> ReviewDecision:
    v = state.get("verification") or {}
    gen = state.get("generation") or {}
    it = state.get("iteration", 0)
    if not state.get("context"):
        return ReviewDecision(action="insufficient", reason="no usable evidence was retrieved")
    if gen.get("insufficient_evidence"):
        if state.get("research_iteration", 0) < max_research and it < max_iterations:
            return ReviewDecision(action="re_research", reason="generator reported insufficient evidence",
                                  followup_queries=(state.get("understanding") or {}).get("search_queries", [])[:2])
        return ReviewDecision(action="accept", reason="insufficient evidence after research budget; answer says so")
    status = v.get("status")
    if status in ("passed", "skipped"):
        return ReviewDecision(action="accept", reason=f"verification {status}")
    if it >= max_iterations:
        return ReviewDecision(action="accept", reason=f"verification {status} but iteration limit "
                                                      f"({max_iterations}) reached; unsupported claims are flagged")
    bad = [c for c in v.get("claims", []) if c["status"] != "supported"]
    if any(c["status"] == "unsupported" for c in bad) and state.get("research_iteration", 0) < max_research:
        return ReviewDecision(action="re_research", reason=f"{len(bad)} claim(s) lack support → gather more evidence",
                              followup_queries=[c["claim"][:200] for c in bad[:3]])
    return ReviewDecision(action="regenerate", reason=f"{len(bad)} unsupported/contradicted claim(s) or citation "
                                                      f"errors → regenerate without them")


@agent_node("review", inputs=["verification", "iteration", "research_iteration"], outputs=["review", "iteration"],
            reason=lambda s: f"verification status '{(s.get('verification') or {}).get('status')}'")
async def review(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    max_it = int(scope.ctx.config("supervisor").params.get("max_iterations", 2))
    max_res = int(scope.ctx.config("research").params.get("max_research_iterations", 2))
    d = review_policy(state, max_it, max_res)
    scope.method = "policy"
    scope.decision = f"{d.action}: {d.reason}"
    update: Dict[str, Any] = {"review": d.model_dump()}
    if d.action == "re_research":
        update["research_iteration"] = state.get("research_iteration", 0) + 1
        update["iteration"] = state.get("iteration", 0) + 1
    elif d.action == "regenerate":
        bad = [c["claim"] for c in (state.get("verification") or {}).get("claims", []) if c["status"] != "supported"]
        update["regeneration_hint"] = ("Remove or qualify these statements, which the evidence does not support: "
                                       + " | ".join(b[:150] for b in bad[:5]))
        update["iteration"] = state.get("iteration", 0) + 1
    return update


@agent_node("clarify", inputs=["understanding"], outputs=["generation"], reason=lambda s: "ambiguous query")
async def clarify(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    q = state["understanding"].get("clarification_question") or "Could you clarify your question?"
    scope.decision = "Asked the user for clarification instead of guessing"
    return {"generation": {"answer": q, "citations": [], "insufficient_evidence": False, "format": "prose"},
            "status": "needs_clarification"}


@agent_node("insufficient", inputs=["route"], outputs=["generation"], reason=lambda s: (s.get("route") or {}).get("reason", ""))
async def insufficient(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    route = state.get("route") or {}
    if route.get("action") == "direct":
        text = ("I answer questions using the documents in this workspace. Ask about their content — "
                "e.g. a policy, a comparison between documents, or a specific fact — and I'll cite the sources.")
        status = "completed"
    else:
        text = ("I can't answer this from the knowledge base: " + route.get("reason", "no supporting evidence found")
                + ". Upload or select documents that cover this topic, or rephrase the question.")
        status = "insufficient_evidence"
    scope.decision = text[:120]
    return {"generation": {"answer": text, "citations": [], "insufficient_evidence": status != "completed",
                           "format": "prose"}, "status": status}


@agent_node("research_gate", inputs=["plan", "task_status", "evidence", "research_iteration"],
            outputs=["plan", "research_iteration"], reason=lambda s: "check research coverage")
async def research_gate(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    """After all planned tasks ran: add follow-up tasks for tasks that found nothing (bounded)."""
    plan = state.get("plan") or {"tasks": []}
    results = state.get("task_results") or {}
    max_res = int(scope.ctx.config("research").params.get("max_research_iterations", 2))
    it = state.get("research_iteration", 0)
    empty = [t for t in plan["tasks"] if t["kind"] in ("retrieve", "hop", "extract")
             and results.get(t["id"], {}).get("evidence_count", 0) == 0]
    if not empty or it >= max_res:
        scope.decision = ("all subtasks produced evidence" if not empty
                          else f"{len(empty)} subtasks empty but research limit {max_res} reached")
        return {"research_iteration": it}
    from app.services.scoring import content_tokens
    new_tasks = []
    for t in empty[:3]:
        kws = " ".join(content_tokens(t.get("query") or t["description"])[:6])
        new_tasks.append({"id": f"{t['id']}r{it + 1}", "description": f"Broadened search for: {t['description']}",
                          "kind": "retrieve", "query": kws, "target_document": t.get("target_document"),
                          "depends_on": []})
    scope.decision = f"{len(empty)} subtasks found no evidence → {len(new_tasks)} broadened follow-up tasks"
    return {"plan": {**plan, "tasks": plan["tasks"] + new_tasks},
            "task_status": {t["id"]: "pending" for t in new_tasks}, "research_iteration": it + 1}
