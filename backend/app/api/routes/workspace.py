"""Workspaces, collections, memory, conversations, retrieval playground, knowledge graph, analytics."""

from __future__ import annotations

import asyncio
import secrets
from collections import Counter
from itertools import combinations
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.agents.tools import extract_entities_text
from app.api.deps import RequestContext, get_context, hash_token, require_role
from app.core.indexer import hybrid_index
from app.db.models import (
    AgentExecution, ApiToken, AuditLog, Collection, Conversation, Document, DocumentCollection, Message,
    UserFeedback, Workspace, WorkspaceMember, WorkflowRun,
)
from app.db.session import session_scope
from app.services import memory as mem
from app.services import retrieval as R
from app.services.scoring import rerank_scores

router = APIRouter(prefix="/api", tags=["workspace"])


def _tctx(ctx: RequestContext, collections=(), documents=()) -> R.ToolContext:
    return R.ToolContext(ctx.organization_id, ctx.workspace_id, ctx.user_id, ctx.role, tuple(collections),
                         tuple(documents))


# ------------------------------------------------------------------ identity / workspaces

@router.get("/me")
async def me(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        rows = s.execute(select(Workspace, WorkspaceMember.role).join(
            WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id).where(
            WorkspaceMember.user_id == ctx.user_id)).all()
        return {"user_id": ctx.user_id, "organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id,
                "role": ctx.role, "workspaces": [{"id": w.id, "name": w.name, "role": r} for w, r in rows]}


class WorkspaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@router.post("/workspaces")
async def create_workspace(body: WorkspaceIn, ctx: RequestContext = Depends(get_context)):
    import re
    with session_scope() as s:
        slug = re.sub(r"[^a-z0-9]+", "-", body.name.lower()).strip("-")[:80] + "-" + secrets.token_hex(3)
        ws = Workspace(organization_id=ctx.organization_id, name=body.name, slug=slug)
        s.add(ws)
        s.flush()
        s.add(WorkspaceMember(workspace_id=ws.id, user_id=ctx.user_id, role="owner"))
        return {"id": ws.id, "name": ws.name}


@router.post("/tokens")
async def create_token(name: str = "api", ctx: RequestContext = Depends(get_context)):
    """Create a bearer token for AUTH_MODE=token. The plaintext is returned once."""
    token = "rag_" + secrets.token_urlsafe(32)
    with session_scope() as s:
        s.add(ApiToken(user_id=ctx.user_id, token_hash=hash_token(token), name=name[:100]))
    return {"token": token, "note": "Store it now; only its hash is kept."}


# ------------------------------------------------------------------ collections

class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""


@router.get("/collections")
async def list_collections(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        rows = s.execute(select(Collection, func.count(DocumentCollection.document_id))
                         .outerjoin(DocumentCollection, DocumentCollection.collection_id == Collection.id)
                         .where(Collection.workspace_id == ctx.workspace_id).group_by(Collection.id)).all()
        return [{"id": c.id, "name": c.name, "description": c.description, "document_count": n,
                 "created_at": c.created_at.isoformat()} for c, n in rows]


@router.post("/collections")
async def create_collection(body: CollectionIn, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        if s.scalar(select(Collection).where(Collection.workspace_id == ctx.workspace_id, Collection.name == body.name)):
            raise HTTPException(status_code=409, detail="Collection name already exists")
        c = Collection(workspace_id=ctx.workspace_id, name=body.name, description=body.description)
        s.add(c)
        s.flush()
        return {"id": c.id, "name": c.name}


def _own_collection(s, ctx, cid) -> Collection:
    c = s.get(Collection, cid)
    if c is None or c.workspace_id != ctx.workspace_id:
        raise HTTPException(status_code=404, detail="Collection not found")
    return c


@router.delete("/collections/{cid}")
async def delete_collection(cid: str, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        s.delete(_own_collection(s, ctx, cid))
    return {"deleted": True}


class MembershipIn(BaseModel):
    document_ids: List[str] = Field(max_length=500)


@router.put("/collections/{cid}/documents")
async def set_collection_documents(cid: str, body: MembershipIn, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        _own_collection(s, ctx, cid)
        valid = set(s.scalars(select(Document.id).where(Document.workspace_id == ctx.workspace_id,
                                                        Document.id.in_(body.document_ids))).all())
        for row in s.scalars(select(DocumentCollection).where(DocumentCollection.collection_id == cid)).all():
            s.delete(row)
        s.flush()
        for did in valid:
            s.add(DocumentCollection(document_id=did, collection_id=cid))
    return {"document_ids": sorted(valid), "ignored": sorted(set(body.document_ids) - valid)}


@router.get("/collections/{cid}/documents")
async def collection_documents(cid: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        _own_collection(s, ctx, cid)
        return list(s.scalars(select(DocumentCollection.document_id).where(DocumentCollection.collection_id == cid)))


# ------------------------------------------------------------------ memory (user-controlled)

class MemoryIn(BaseModel):
    kind: str
    content: str = Field(min_length=1, max_length=4000)
    approved: bool = True
    ttl_days: Optional[int] = Field(default=None, ge=1, le=3650)


@router.get("/memory")
async def list_memory(kind: Optional[str] = None, ctx: RequestContext = Depends(get_context)):
    return await asyncio.to_thread(mem.list_memory, _tctx(ctx), kind)


@router.post("/memory")
async def add_memory(body: MemoryIn, ctx: RequestContext = Depends(get_context)):
    try:
        return await asyncio.to_thread(mem.save_memory, _tctx(ctx), body.kind, body.content, body.approved,
                                       None, body.ttl_days)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


class MemoryPatch(BaseModel):
    content: Optional[str] = Field(default=None, max_length=4000)
    approved: Optional[bool] = None


@router.patch("/memory/{memory_id}")
async def patch_memory(memory_id: str, body: MemoryPatch, ctx: RequestContext = Depends(get_context)):
    try:
        return await asyncio.to_thread(mem.update_memory, _tctx(ctx), memory_id, body.content, body.approved)
    except mem.MemoryAccessError:
        raise HTTPException(status_code=404, detail="Memory not found")


@router.delete("/memory/{memory_id}")
async def delete_memory(memory_id: str, ctx: RequestContext = Depends(get_context)):
    n = await asyncio.to_thread(mem.delete_memory, _tctx(ctx), memory_id)
    if not n:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": n}


@router.delete("/memory")
async def delete_all_memory(ctx: RequestContext = Depends(get_context)):
    return {"deleted": await asyncio.to_thread(mem.delete_memory, _tctx(ctx))}


@router.get("/conversations")
async def conversations(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        rows = s.scalars(select(Conversation).where(Conversation.workspace_id == ctx.workspace_id,
                                                    Conversation.user_id == ctx.user_id)
                         .order_by(Conversation.updated_at.desc()).limit(50)).all()
        return [{"id": c.id, "title": c.title, "updated_at": c.updated_at.isoformat()} for c in rows]


@router.get("/conversations/{cid}/messages")
async def conversation_messages(cid: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        c = s.get(Conversation, cid)
        if c is None or c.workspace_id != ctx.workspace_id or c.user_id != ctx.user_id:
            raise HTTPException(status_code=404, detail="Conversation not found")
        msgs = s.scalars(select(Message).where(Message.conversation_id == cid).order_by(Message.created_at)).all()
        return [{"id": m.id, "role": m.role, "content": m.content, "run_id": m.run_id, "citations": m.citations,
                 "created_at": m.created_at.isoformat()} for m in msgs]


@router.delete("/conversations/{cid}")
async def delete_conversation(cid: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        c = s.get(Conversation, cid)
        if c is None or c.workspace_id != ctx.workspace_id or c.user_id != ctx.user_id:
            raise HTTPException(status_code=404, detail="Conversation not found")
        s.delete(c)
    return {"deleted": True}


# ------------------------------------------------------------------ retrieval playground

class PlaygroundIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    collection_ids: List[str] = Field(default_factory=list)
    rerank: bool = True


@router.post("/retrieval/playground")
async def playground(body: PlaygroundIn, ctx: RequestContext = Depends(get_context)):
    tctx = _tctx(ctx, body.collection_ids)

    def run():
        dense = R.dense_search(tctx, body.query, body.top_k)
        sparse = R.sparse_search(tctx, body.query, body.top_k)
        hybrid = R.rrf_fuse([l for l in (dense, sparse) if l], k=body.rrf_k)[:body.top_k]
        reranked, method = [], None
        if body.rerank and hybrid:
            scores, method = rerank_scores(body.query, [c.text for c in hybrid])
            order = sorted(range(len(hybrid)), key=lambda i: scores[i], reverse=True)
            reranked = [{**hybrid[i].to_evidence(), "rerank": round(scores[i], 4), "before": i + 1, "after": r + 1}
                        for r, i in enumerate(order)]
        view = lambda cs: [c.to_evidence() for c in cs]  # noqa: E731
        return {"dense": view(dense), "sparse": view(sparse), "hybrid": view(hybrid), "reranked": reranked,
                "rerank_method": method}
    return await asyncio.to_thread(run)


# ------------------------------------------------------------------ knowledge graph

@router.get("/knowledge-graph")
async def knowledge_graph(max_nodes: int = 60, ctx: RequestContext = Depends(get_context)):
    """Entity co-occurrence graph computed from the workspace's indexed chunks (pattern-based entity extraction)."""
    def build():
        allowed = R.accessible_documents(_tctx(ctx))
        chunks = [c for c in hybrid_index.workspace_chunks(ctx.workspace_id)
                  if c["metadata"].get("source_doc_id") in allowed]
        freq, docs, pairs = Counter(), {}, Counter()
        for c in chunks[:3000]:
            ents = list(dict.fromkeys(e for e in extract_entities_text(c["text"]) if len(e) > 2))[:12]
            for e in ents:
                freq[e] += 1
                docs.setdefault(e, set()).add(c["metadata"].get("source_doc_name", ""))
            for a, b in combinations(sorted(ents), 2):
                pairs[(a, b)] += 1
        top = {e for e, _ in freq.most_common(min(max_nodes, 150))}
        nodes = [{"id": e, "count": freq[e], "documents": sorted(docs[e])[:5]} for e in top]
        edges = [{"source": a, "target": b, "weight": w} for (a, b), w in pairs.most_common(400)
                 if a in top and b in top and w >= 2]
        return {"nodes": nodes, "edges": edges, "chunks_scanned": min(len(chunks), 3000),
                "method": "regex entity extraction + chunk co-occurrence"}
    return await asyncio.to_thread(build)


# ------------------------------------------------------------------ analytics

@router.get("/analytics/summary")
async def analytics(ctx: RequestContext = Depends(get_context)):
    ws = ctx.workspace_id
    with session_scope() as s:
        by_wf = s.execute(select(WorkflowRun.workflow, func.count(), func.avg(WorkflowRun.latency_ms),
                                 func.sum(WorkflowRun.input_tokens + WorkflowRun.output_tokens),
                                 func.sum(WorkflowRun.cost_usd))
                          .where(WorkflowRun.workspace_id == ws).group_by(WorkflowRun.workflow)).all()
        by_status = dict(s.execute(select(WorkflowRun.verification_status, func.count())
                                   .where(WorkflowRun.workspace_id == ws)
                                   .group_by(WorkflowRun.verification_status)).all())
        by_agent = s.execute(select(AgentExecution.agent_id, func.count(), func.avg(AgentExecution.latency_ms),
                                    func.sum(AgentExecution.input_tokens + AgentExecution.output_tokens),
                                    func.sum(AgentExecution.cost_usd))
                             .join(WorkflowRun, WorkflowRun.id == AgentExecution.run_id)
                             .where(WorkflowRun.workspace_id == ws).group_by(AgentExecution.agent_id)).all()
        recent = s.execute(select(WorkflowRun.created_at, WorkflowRun.latency_ms, WorkflowRun.workflow,
                                  WorkflowRun.input_tokens + WorkflowRun.output_tokens)
                           .where(WorkflowRun.workspace_id == ws).order_by(WorkflowRun.created_at.desc())
                           .limit(100)).all()
        fb = dict(s.execute(select(UserFeedback.rating, func.count()).where(UserFeedback.workspace_id == ws)
                            .group_by(UserFeedback.rating)).all())
        audits = s.scalar(select(func.count(AuditLog.id)).where(AuditLog.workspace_id == ws))
    return {
        "workflows": [{"workflow": w or "none", "runs": n, "avg_latency_ms": round(l or 0, 1), "tokens": int(t or 0),
                       "cost_usd": round(c or 0, 6)} for w, n, l, t, c in by_wf],
        "verification": {k or "n/a": v for k, v in by_status.items()},
        "agents": [{"agent_id": a, "executions": n, "avg_latency_ms": round(l or 0, 1), "tokens": int(t or 0),
                    "cost_usd": round(c or 0, 6)} for a, n, l, t, c in by_agent],
        "recent": [{"ts": ts.isoformat(), "latency_ms": l, "workflow": w, "tokens": t} for ts, l, w, t in reversed(recent)],
        "feedback": {"positive": fb.get(1, 0), "negative": fb.get(-1, 0)},
        "audit_events": audits,
    }


@router.get("/audit")
async def audit_log(limit: int = 100, ctx: RequestContext = Depends(require_role("admin"))):
    with session_scope() as s:
        rows = s.scalars(select(AuditLog).where(AuditLog.workspace_id == ctx.workspace_id)
                         .order_by(AuditLog.ts.desc()).limit(min(limit, 500))).all()
        return [{"ts": r.ts.isoformat(), "user_id": r.user_id, "action": r.action, "resource_type": r.resource_type,
                 "resource_id": r.resource_id, "details": r.details} for r in rows]
