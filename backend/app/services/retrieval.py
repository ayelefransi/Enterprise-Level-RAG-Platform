"""Tenant-aware retrieval service used by the agent tools.

The workspace filter and the document ACL are applied here from the
``ToolContext`` — agents cannot widen them through tool arguments.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import select

from app.core.embedder import embedder
from app.core.indexer import hybrid_index
from app.db.models import Document, DocumentCollection
from app.db.session import session_scope
from app.services.cache import make_key, retrieval_cache
from app.services.security import scan_injection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    organization_id: str
    workspace_id: str
    user_id: str
    role: str
    collection_ids: Tuple[str, ...] = ()
    document_ids: Tuple[str, ...] = ()
    run_id: str = ""


@dataclass
class Candidate:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    scores: Dict[str, float] = field(default_factory=dict)
    method: str = "hybrid"
    query: str = ""

    def to_evidence(self, task_id: Optional[str] = None) -> Dict[str, Any]:
        m = self.metadata
        return {
            "evidence_id": f"ev_{self.chunk_id[:40]}",
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_doc": m.get("source_doc_name", ""),
            "source_doc_id": m.get("source_doc_id", ""),
            "page_number": (m.get("page_number") or None),
            "section_title": (m.get("section_title") or None),
            "parent_chunk_id": (m.get("parent_chunk_id") or None),
            "scores": {k: round(float(v), 6) for k, v in self.scores.items()},
            "retrieval_method": self.method,
            "query": self.query,
            "task_id": task_id,
            "injection_flags": scan_injection(self.text),
        }


# ------------------------------------------------------------------ ACL

def accessible_documents(tctx: ToolContext) -> Dict[str, Dict[str, Any]]:
    """Documents this user may read in this workspace, honoring collection/document scoping."""
    with session_scope() as s:
        docs = s.scalars(select(Document).where(Document.workspace_id == tctx.workspace_id)).all()
        allowed = {}
        for d in docs:
            if d.visibility == "restricted" and tctx.role not in (d.allowed_roles or []) and tctx.role != "owner":
                continue
            allowed[d.id] = {"id": d.id, "name": d.name, "status": d.status, "chunk_count": d.chunk_count}
        if tctx.collection_ids:
            in_cols = set(s.scalars(select(DocumentCollection.document_id).where(
                DocumentCollection.collection_id.in_(list(tctx.collection_ids)))).all())
            allowed = {k: v for k, v in allowed.items() if k in in_cols}
    if tctx.document_ids:
        allowed = {k: v for k, v in allowed.items() if k in set(tctx.document_ids)}
    return allowed


def _base_where(tctx: ToolContext, doc_ids: Optional[Iterable[str]]) -> Dict[str, Any]:
    where: Dict[str, Any] = {"workspace_id": tctx.workspace_id}
    if doc_ids is not None:
        where["source_doc_id"] = list(doc_ids)
    return where


def _scope_doc_ids(tctx: ToolContext, requested: Optional[List[str]] = None) -> Optional[List[str]]:
    """None = whole workspace allowed (fast path); list = explicit allow-list."""
    allowed = accessible_documents(tctx)
    scoped = bool(tctx.collection_ids or tctx.document_ids) or _has_restricted(tctx)
    if requested:
        return [d for d in requested if d in allowed]
    return list(allowed) if scoped else None


def _has_restricted(tctx: ToolContext) -> bool:
    with session_scope() as s:
        return s.scalar(select(Document.id).where(
            Document.workspace_id == tctx.workspace_id, Document.visibility == "restricted").limit(1)) is not None


def resolve_document_names(tctx: ToolContext, names: List[str]) -> Dict[str, str]:
    """Fuzzy-match document names mentioned in a query to accessible document ids."""
    allowed = accessible_documents(tctx)
    out = {}
    for n in names:
        key = re.sub(r"\W+", " ", n.lower()).strip()
        for d in allowed.values():
            dn = re.sub(r"\W+", " ", d["name"].lower()).strip()
            stem = re.sub(r"\s+(pdf|docx|md|txt|html|csv)$", "", dn)
            if key and (key in dn or stem in key or key in stem):
                out[n] = d["id"]
                break
    return out


# ------------------------------------------------------------------ search primitives

def dense_search(tctx: ToolContext, query: str, top_k: int = 30,
                 doc_ids: Optional[List[str]] = None, filters: Optional[Dict[str, Any]] = None) -> List[Candidate]:
    scope = _scope_doc_ids(tctx, doc_ids)
    if scope == []:
        return []
    where = {**(filters or {}), **_base_where(tctx, scope)}
    emb = embedder.embed_query(query) or None
    hits = hybrid_index.search_dense(emb, top_k=top_k, where=where, query_text=query)
    return [Candidate(cid, text, meta, {"dense": score}, "dense", query) for cid, score, text, meta in hits]


def sparse_search(tctx: ToolContext, query: str, top_k: int = 30,
                  doc_ids: Optional[List[str]] = None, filters: Optional[Dict[str, Any]] = None) -> List[Candidate]:
    scope = _scope_doc_ids(tctx, doc_ids)
    if scope == []:
        return []
    where = {**(filters or {}), **_base_where(tctx, scope)}
    hits = hybrid_index.search_sparse(query, top_k=top_k, where=where)
    return [Candidate(cid, text, meta, {"sparse": score}, "sparse", query) for cid, score, text, meta in hits]


def rrf_fuse(lists: List[List[Candidate]], k: int = 60) -> List[Candidate]:
    fused: Dict[str, Candidate] = {}
    for lst in lists:
        for rank, c in enumerate(lst):
            cur = fused.get(c.chunk_id)
            if cur is None:
                cur = Candidate(c.chunk_id, c.text, c.metadata, {}, "hybrid", c.query)
                fused[c.chunk_id] = cur
            for sk, sv in c.scores.items():
                cur.scores[sk] = max(cur.scores.get(sk, float("-inf")), sv)
            cur.scores["rrf"] = cur.scores.get("rrf", 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.values(), key=lambda c: c.scores["rrf"], reverse=True)


def hybrid_search(tctx: ToolContext, query: str, top_k: int = 20, dense_top_k: int = 30, sparse_top_k: int = 30,
                  rrf_k: int = 60, doc_ids: Optional[List[str]] = None,
                  filters: Optional[Dict[str, Any]] = None) -> List[Candidate]:
    key = make_key("hyb", tctx.workspace_id, tctx.role, tctx.collection_ids, tctx.document_ids, hybrid_index.version,
                   query, top_k, dense_top_k, sparse_top_k, rrf_k, doc_ids, filters)
    cached = retrieval_cache.get(key)
    if cached is not None:
        return [Candidate(**c) for c in cached]
    dense = dense_search(tctx, query, dense_top_k, doc_ids, filters)
    sparse = sparse_search(tctx, query, sparse_top_k, doc_ids, filters)
    result = rrf_fuse([l for l in (dense, sparse) if l], k=rrf_k)[:top_k]
    retrieval_cache.set(key, [c.__dict__ for c in result])
    return result


def multi_query_search(tctx: ToolContext, queries: List[str], top_k: int = 20, **kw) -> List[Candidate]:
    lists = [hybrid_search(tctx, q, top_k=top_k, **kw) for q in queries if q.strip()]
    fused = rrf_fuse(lists, k=kw.get("rrf_k", 60))
    return fused[:top_k]


def get_chunks(tctx: ToolContext, chunk_ids: List[str]) -> List[Candidate]:
    allowed = accessible_documents(tctx)
    rows = hybrid_index.get_chunks_by_ids(chunk_ids, workspace_id=tctx.workspace_id)
    return [Candidate(r["id"], r["text"], r["metadata"], {}, "lookup")
            for r in rows if r["metadata"].get("source_doc_id") in allowed]


def parent_text(tctx: ToolContext, parent_chunk_id: str) -> Optional[Dict[str, Any]]:
    """Parent chunks live in the relational store (they are not embedded)."""
    from app.db.models import Chunk as ChunkRow
    allowed = accessible_documents(tctx)
    with session_scope() as s:
        row = s.get(ChunkRow, parent_chunk_id)
        if row is None or row.workspace_id != tctx.workspace_id or row.document_id not in allowed:
            return None
        return {"id": row.id, "text": row.text, "document_id": row.document_id, "section_title": row.section_title,
                "page_number": row.page_number}


def document_sections(tctx: ToolContext, document_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    from app.db.models import Chunk as ChunkRow
    if document_id not in accessible_documents(tctx):
        return []
    with session_scope() as s:
        rows = s.scalars(select(ChunkRow).where(
            ChunkRow.workspace_id == tctx.workspace_id, ChunkRow.document_id == document_id,
            ChunkRow.kind == "parent").order_by(ChunkRow.chunk_index).limit(limit)).all()
        return [{"id": r.id, "section_title": r.section_title, "page_number": r.page_number,
                 "text": r.text[:2000]} for r in rows]
