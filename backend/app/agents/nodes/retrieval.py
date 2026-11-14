"""Retrieval Agent: hybrid multi-query retrieval and hop retrieval."""

from __future__ import annotations

from typing import Any, Dict, List

from app.agents.base import AgentScope, agent_node
from app.agents.nodes.common import candidates_to_evidence


def _queries(state: Dict[str, Any]) -> List[str]:
    u = state.get("understanding") or {}
    rv = state.get("review") or {}
    if rv.get("action") == "re_research" and rv.get("followup_queries"):
        return rv["followup_queries"]
    qs = list(u.get("search_queries") or [])
    if u.get("resolved_query"):
        qs.insert(0, u["resolved_query"])
    return qs or [state["query"]]


async def run_hybrid(scope: AgentScope, queries: List[str], doc_ids=None, top_k=None) -> List[Dict[str, Any]]:
    p = scope.cfg.params
    args = dict(query=queries[0], top_k=int(top_k or p.get("top_k", 20)), dense_top_k=int(p.get("dense_top_k", 30)),
                sparse_top_k=int(p.get("sparse_top_k", 30)), rrf_k=int(p.get("rrf_k", 60)))
    if len(queries) > 1:
        args["queries"] = queries[:6]
    if doc_ids:
        args["document_ids"] = doc_ids
    return await scope.tool("hybrid_search", **args)


@agent_node("retrieve", inputs=["understanding", "review", "collection_ids", "document_ids"], outputs=["evidence"],
            on_error=lambda s, e: {"evidence": []},
            reason=lambda s: ("re-research requested by supervisor" if (s.get("review") or {}).get("action")
                              == "re_research" else "initial evidence retrieval"))
async def retrieve(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    queries = _queries(state)
    cands = await run_hybrid(scope, queries)
    ev = candidates_to_evidence(cands, method="multi_query_hybrid" if len(queries) > 1 else "hybrid")
    flagged = sum(1 for e in ev if e["injection_flags"])
    scope.method = "dense+bm25+rrf"
    scope.decision = (f"{len(queries)} queries → {len(ev)} candidates"
                      + (f"; {flagged} flagged for possible prompt injection" if flagged else ""))
    return {"evidence": ev}


@agent_node("hop_retrieve", inputs=["hops", "bridge_entities", "understanding"], outputs=["evidence", "hops"],
            on_error=lambda s, e: {"hops": [{"hop": len(s.get("hops") or []) + 1, "query": "", "found": 0,
                                             "error": str(e)[:200]}]},
            reason=lambda s: f"hop {len(s.get('hops') or []) + 1}")
async def hop_retrieve(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    hop_no = len(state.get("hops") or []) + 1
    u = state["understanding"]
    rv = state.get("review") or {}
    if rv.get("action") == "re_research" and rv.get("followup_queries"):
        queries = rv["followup_queries"]
    elif hop_no == 1:
        queries = [u.get("resolved_query") or u["normalized_query"]] + u.get("search_queries", [])[:2]
    else:
        bridges = state.get("bridge_entities") or []
        base = u["normalized_query"]
        queries = [f"{b} {base}" for b in bridges[:3]] + [b for b in bridges[:2]]
    seen = {e["chunk_id"] for e in state.get("evidence") or []}
    cands = await run_hybrid(scope, queries)
    ev = candidates_to_evidence(cands, task_id=f"hop{hop_no}", method=f"hop{hop_no}_hybrid")
    new = [e for e in ev if e["chunk_id"] not in seen]
    scope.method = "dense+bm25+rrf"
    scope.decision = f"hop {hop_no}: {len(queries)} queries → {len(new)} new chunks"
    return {"evidence": ev, "hops": [{"hop": hop_no, "queries": queries, "found": len(ev), "new": len(new),
                                      "bridges_used": state.get("bridge_entities") or []}]}
