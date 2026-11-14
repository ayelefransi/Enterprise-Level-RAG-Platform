"""Reranking Agent and Context Optimization Agent."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

from app.agents.base import AgentScope, agent_node
from app.agents.nodes.common import best_score
from app.core.embedder import embedder
from app.services.scoring import content_tokens, lexical_overlap


def _tokens(t: str) -> int:
    return max(1, len(t) // 4)


def _passthrough(state):
    ev = sorted(state.get("evidence") or [], key=best_score, reverse=True)
    return {"ranked_evidence": ev[:10]}


@agent_node("rerank", inputs=["evidence", "understanding"], outputs=["ranked_evidence"],
            on_skip=_passthrough, on_error=lambda s, e: _passthrough(s),
            reason=lambda s: f"{len(s.get('evidence') or [])} candidates to score")
async def rerank(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    u = state["understanding"]
    q = u.get("resolved_query") or u["normalized_query"]
    pool = sorted(state.get("evidence") or [], key=best_score, reverse=True)[:40]
    if not pool:
        scope.decision = "no candidates"
        return {"ranked_evidence": []}
    before = {e["chunk_id"]: i for i, e in enumerate(pool)}
    res = await scope.tool("cross_encoder_rerank", query=q, texts=[e["text"][:1500] for e in pool])
    scores, method = res["scores"], res["method"]
    lexical = method.startswith("lexical")
    min_score = 0.0 if lexical else float(scope.param("min_score", -5.0))
    ranked = []
    for e, s in zip(pool, scores):
        # injection-flagged chunks are kept as evidence but ranked down
        penalty = 0.5 if e.get("injection_flags") else 0.0
        ranked.append({**e, "scores": {**e["scores"], "rerank": round(float(s) - penalty, 5)}})
    ranked.sort(key=lambda e: e["scores"]["rerank"], reverse=True)
    kept = [e for e in ranked if e["scores"]["rerank"] > min_score][:int(scope.param("top_k", 10))]
    if not kept and ranked and not lexical:
        kept = ranked[:3]   # model scores are relative; keep the best few and let verification decide
    # in lexical-fallback mode a candidate sharing no query term is treated as irrelevant
    changes = [{"chunk_id": e["chunk_id"][:24], "before": before[e["chunk_id"]] + 1, "after": i + 1,
                "score": e["scores"]["rerank"]} for i, e in enumerate(kept)]
    scope.method = method
    scope.decision = (f"{method}: {len(pool)} → {len(kept)} kept, {len(pool) - len(kept)} removed; "
                      f"{sum(1 for c in changes if c['before'] != c['after'])} rank changes")
    await scope.ctx.emit("rank_changes", "reranking", changes=changes)
    return {"ranked_evidence": kept}


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    return len(sa & sb) / max(1, len(sa | sb))


def _mmr(items: List[Dict[str, Any]], k: int, lam: float) -> List[int]:
    texts = [e["text"] for e in items]
    try:
        embs = embedder.embed_texts(texts)
        mat = np.asarray(embs, dtype=np.float32) if embs and len(embs) == len(texts) else None
    except Exception:  # noqa: BLE001
        mat = None
    if mat is not None and np.linalg.norm(mat, axis=1).min() > 0:
        mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
        sim = mat @ mat.T
    else:
        sim = np.array([[_jaccard(a, b) for b in texts] for a in texts])
    rel = np.array([best_score(e) for e in items], dtype=np.float32)
    if rel.max() > rel.min():
        rel = (rel - rel.min()) / (rel.max() - rel.min())
    selected: List[int] = []
    cand = list(range(len(items)))
    while cand and len(selected) < k:
        def score(i):
            div = max((sim[i][j] for j in selected), default=0.0)
            return lam * rel[i] - (1 - lam) * div
        best = max(cand, key=score)
        selected.append(best)
        cand.remove(best)
    return selected


def _compress(text: str, query: str, budget_tokens: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    if _tokens(text) <= budget_tokens or len(sents) <= 2:
        return text
    scored = sorted(range(len(sents)), key=lambda i: lexical_overlap(query, sents[i]), reverse=True)
    keep, used = set(), 0
    for i in scored:
        t = _tokens(sents[i])
        if used + t > budget_tokens and keep:
            break
        keep.add(i)
        used += t
    return " ".join(sents[i] for i in sorted(keep))


@agent_node("optimize", inputs=["ranked_evidence"], outputs=["context", "context_stats"],
            on_skip=lambda s: {"context": (s.get("ranked_evidence") or [])[:6]},
            on_error=lambda s, e: {"context": (s.get("ranked_evidence") or [])[:6]},
            reason=lambda s: f"{len(s.get('ranked_evidence') or [])} ranked chunks to fit the context window")
async def optimize(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    u = state["understanding"]
    q = u.get("resolved_query") or u["normalized_query"]
    items = list(state.get("ranked_evidence") or [])
    tokens_before = sum(_tokens(e["text"]) for e in items)
    # 1) dedupe
    deduped: List[Dict[str, Any]] = []
    for e in items:
        if any(_jaccard(e["text"], d["text"]) > 0.85 for d in deduped):
            continue
        deduped.append(e)
    dupes = len(items) - len(deduped)
    # 2) MMR — comparative runs keep more so every document stays represented
    k = int(scope.param("final_top_k", 6)) + (4 if state.get("workflow") == "comparative" else 0)
    lam = float(scope.param("mmr_lambda", 0.7))
    order = _mmr(deduped, k, lam) if len(deduped) > k else list(range(len(deduped)))
    selected = [deduped[i] for i in order]
    if state.get("workflow") == "comparative":   # guarantee per-document coverage
        docs = {e["source_doc"] for e in selected}
        for e in deduped:
            if e["source_doc"] not in docs:
                selected.append(e)
                docs.add(e["source_doc"])
    # 3) parent expansion for short, highly ranked children
    budget = int(scope.param("max_context_tokens", 3000))
    expanded = 0
    for i, e in enumerate(selected[:3]):
        if e.get("parent_chunk_id") and _tokens(e["text"]) < 120:
            parent = await scope.tool("expand_parent_context", parent_chunk_id=e["parent_chunk_id"])
            if parent and parent.get("text") and _tokens(parent["text"]) < budget // 3:
                selected[i] = {**e, "text": parent["text"], "expanded_from_parent": True}
                expanded += 1
    # 4) compression within budget (evidence ids unchanged → citations preserved)
    total = sum(_tokens(e["text"]) for e in selected)
    if total > budget:
        per = max(80, budget // max(1, len(selected)))
        selected = [{**e, "text": _compress(e["text"], q, per), "compressed": True} for e in selected]
    tokens_after = sum(_tokens(e["text"]) for e in selected)
    kept_docs = {e["source_doc"] for e in selected}
    dropped_docs = sorted({e["source_doc"] for e in items} - kept_docs)
    savings = 1 - tokens_after / max(1, tokens_before)
    risk = "high" if dropped_docs and state.get("workflow") == "comparative" else \
           ("medium" if dropped_docs or savings > 0.6 else "low")
    stats = {"input_chunks": len(items), "output_chunks": len(selected), "duplicates_removed": dupes,
             "mmr_dropped": max(0, len(deduped) - len(order)), "parents_expanded": expanded,
             "tokens_before": tokens_before, "tokens_after": tokens_after,
             "token_savings_pct": round(savings * 100, 1), "information_loss_risk": risk,
             "dropped_sources": dropped_docs}
    scope.method = "dedupe+mmr+parent_expansion+extractive_compression"
    scope.decision = (f"{len(items)} → {len(selected)} chunks, {stats['token_savings_pct']}% fewer tokens, "
                      f"loss risk {risk}")
    return {"context": selected, "context_stats": stats}
