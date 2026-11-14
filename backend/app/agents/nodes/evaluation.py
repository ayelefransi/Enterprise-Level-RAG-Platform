"""Evaluation Agent: per-run (online) metrics + offline retrieval/answer metrics.

Online metrics need no ground truth; ``context_precision`` online is a proxy
(fraction of context chunks the answer cites/relies on) and is labelled so.
Offline metrics (recall@K, MRR, NDCG, context recall) need labelled cases.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from app.agents.base import AgentScope, agent_node
from app.services.scoring import content_tokens, lexical_overlap


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(retrieved[:k])) / len(rel) if rel else 0.0


def mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for i, r in enumerate(retrieved, 1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], 1) if r in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(rel)) + 1))
    return dcg / ideal if ideal else 0.0


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    top = list(retrieved[:k])
    return sum(1 for r in top if r in set(relevant)) / len(top) if top else 0.0


def answer_relevancy(query: str, answer: str) -> float:
    """Embedding cosine when an embedder works, else query-term coverage. Method returned alongside."""
    try:
        from app.core.embedder import embedder
        import numpy as np
        embs = embedder.embed_texts([query, answer])
        if embs and len(embs) == 2:
            a, b = np.asarray(embs[0]), np.asarray(embs[1])
            if np.linalg.norm(a) and np.linalg.norm(b):
                return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    except Exception:  # noqa: BLE001
        pass
    return lexical_overlap(query, answer)


def online_metrics(state: Dict[str, Any]) -> Dict[str, Any]:
    gen = state.get("generation") or {}
    ver = state.get("verification") or {}
    ctx = state.get("context") or []
    runs = state.get("agent_runs") or []
    claims = ver.get("claims") or []
    total_claims = len(claims)
    cited = {c["index"] for c in gen.get("citations", [])}
    used_ev = {e for c in claims for e in c.get("evidence_ids", [])}
    ctx_used = sum(1 for i, e in enumerate(ctx, 1) if i in cited or e["evidence_id"] in used_ev)
    n_cit = sum(len(c.get("cited_indices", [])) for c in claims)
    bad_cit = len(ver.get("citation_errors") or [])
    answer_tokens = set(content_tokens(gen.get("answer", "")))
    ctx_tokens = set(t for e in ctx for t in content_tokens(e["text"]))
    return {
        "faithfulness": round(ver.get("supported", 0) / total_claims, 3) if total_claims else None,
        "groundedness": round(len(answer_tokens & ctx_tokens) / len(answer_tokens), 3) if answer_tokens else None,
        "citation_correctness": round(max(0, n_cit - bad_cit) / n_cit, 3) if n_cit else None,
        "answer_relevancy": round(answer_relevancy(state["query"], gen.get("answer", "")), 3)
        if gen.get("answer") else None,
        "context_precision_proxy": round(ctx_used / len(ctx), 3) if ctx else None,
        "claims": total_claims,
        "verification_status": ver.get("status"),
        "verification_method": ver.get("method"),
        "latency_ms": round(sum(r.get("latency_ms", 0) for r in runs if not r.get("parallel_group")), 1),
        "input_tokens": sum(r.get("input_tokens", 0) for r in runs),
        "output_tokens": sum(r.get("output_tokens", 0) for r in runs),
        "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in runs), 6),
        "agents_run": len([r for r in runs if r.get("status") != "skipped"]),
        "notes": "context_precision_proxy = share of context chunks cited or used as support; "
                 "answer_relevancy via embedding cosine or term coverage",
    }


def offline_metrics(retrieved_chunk_ids: List[str], retrieved_docs: List[str], relevant_chunk_ids: List[str],
                    expected_sources: List[str], answer: str, expected_answer: str, online: Dict[str, Any],
                    context_texts: Optional[List[str]] = None, k: int = 5) -> Dict[str, Any]:
    exp_docs = [s.lower() for s in expected_sources]
    got_docs = [d.lower() for d in retrieved_docs]
    ids, rel = (retrieved_chunk_ids, relevant_chunk_ids) if relevant_chunk_ids else (got_docs, exp_docs)
    exp_tokens = set(content_tokens(expected_answer))
    m = {
        f"recall@{k}": round(recall_at_k(ids, rel, k), 3) if rel else None,
        "mrr": round(mrr(ids, rel), 3) if rel else None,
        f"ndcg@{k}": round(ndcg_at_k(ids, rel, k), 3) if rel else None,
        "context_precision": round(precision_at_k(ids, rel, k), 3) if rel else None,
        "context_recall": context_recall(expected_answer, context_texts or []),
        "answer_correctness_token_f1": None,
        "label_level": "chunk" if relevant_chunk_ids else "document",
    }
    if exp_tokens:
        ans = set(content_tokens(answer))
        p = len(ans & exp_tokens) / len(ans) if ans else 0.0
        r = len(ans & exp_tokens) / len(exp_tokens)
        m["answer_correctness_token_f1"] = round(2 * p * r / (p + r), 3) if p + r else 0.0
    return {**online, **m}


@agent_node("evaluate", inputs=["generation", "verification"], outputs=["evaluation"],
            on_skip=lambda s: {"evaluation": {}}, on_error=lambda s, e: {"evaluation": {"error": str(e)[:200]}},
            reason=lambda s: "score the completed workflow")
async def evaluate(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    m = online_metrics(state)
    try:
        import ragas  # noqa: F401
        m["ragas_available"] = True   # offline dataset runs use RAGAS when installed (see eval route)
    except ImportError:
        m["ragas_available"] = False
    scope.method = "online_metrics"
    scope.decision = (f"faithfulness={m['faithfulness']}, citation_correctness={m['citation_correctness']}, "
                      f"relevancy={m['answer_relevancy']}")
    return {"evaluation": m}


def context_recall(expected_answer: str, context_texts: List[str]) -> Optional[float]:
    """Share of expected-answer content terms present in the retrieved context."""
    exp = set(content_tokens(expected_answer))
    if not exp:
        return None
    ctx = set(t for x in context_texts for t in content_tokens(x))
    return round(len(exp & ctx) / len(exp), 3)
