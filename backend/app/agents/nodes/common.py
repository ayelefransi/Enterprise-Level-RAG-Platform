"""Helpers shared by agent nodes."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.retrieval import Candidate
from app.services.security import fence_untrusted


def candidates_to_evidence(cands: List[Any], task_id: str | None = None, method: str | None = None) -> List[Dict]:
    out = []
    for c in cands:
        if isinstance(c, dict):
            c = Candidate(**c)
        ev = c.to_evidence(task_id)
        if method:
            ev["retrieval_method"] = method
        out.append(ev)
    return out


def best_score(ev: Dict[str, Any]) -> float:
    s = ev.get("scores", {})
    for k in ("rerank", "rrf", "dense", "sparse"):
        if k in s:
            return float(s[k])
    return 0.0


def fenced_context(context: List[Dict[str, Any]], max_chars: int = 1800) -> str:
    blocks = []
    for i, ev in enumerate(context, 1):
        label = ev.get("source_doc", "")
        if ev.get("page_number"):
            label += f", p.{ev['page_number']}"
        if ev.get("section_title"):
            label += f", §{ev['section_title']}"
        blocks.append(f"[{i}] " + fence_untrusted(ev["evidence_id"], ev["text"][:max_chars], label))
    return "\n\n".join(blocks)


def evidence_brief(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {"evidence_id": ev["evidence_id"], "source_doc": ev.get("source_doc"), "page": ev.get("page_number"),
            "score": round(best_score(ev), 4), "text": ev["text"][:160]}
