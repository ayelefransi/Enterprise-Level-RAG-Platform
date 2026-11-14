"""Document management API routes (tenant-scoped, persisted)."""

import asyncio
import hashlib
import logging
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, select

from app.api.deps import RequestContext, get_context, require_role
from app.core.chunker import chunk_document
from app.core.embedder import embedder
from app.core.indexer import hybrid_index
from app.core.parser import parse_document
from app.db.models import AuditLog, Chunk as ChunkRow, Collection, Document, DocumentCollection, utcnow
from app.db.session import session_scope
from app.models.document import Chunk, ChunkMetadata, DocumentDetail, DocumentStatus

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _status(d: Document) -> DocumentStatus:
    return DocumentStatus(id=d.id, name=d.name, file_type=d.file_type, status=d.status, chunk_count=d.chunk_count,
                          token_count=d.token_count, page_count=d.page_count, error=d.error,
                          uploaded_at=d.created_at.isoformat() if d.created_at else "",
                          indexed_at=d.indexed_at.isoformat() if d.indexed_at else None)


def _get_doc(s, ctx: RequestContext, doc_id: str) -> Document:
    d = s.get(Document, doc_id)
    if d is None or d.workspace_id != ctx.workspace_id:
        raise HTTPException(status_code=404, detail="Document not found")
    if d.visibility == "restricted" and ctx.role not in (d.allowed_roles or []) and ctx.role != "owner":
        raise HTTPException(status_code=404, detail="Document not found")
    return d


def audit(ctx: RequestContext, action: str, rtype: str, rid: str, **details):
    with session_scope() as s:
        s.add(AuditLog(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, user_id=ctx.user_id,
                       action=action, resource_type=rtype, resource_id=rid, details=details))


def _row(c: Chunk, ws: str, doc_id: str, kind: str) -> ChunkRow:
    return ChunkRow(id=c.id, workspace_id=ws, document_id=doc_id, parent_id=c.metadata.parent_chunk_id, kind=kind,
                    text=c.text, token_count=c.token_count, chunk_index=c.metadata.chunk_index,
                    page_number=c.metadata.page_number, section_title=c.metadata.section_title,
                    meta={"is_table": c.metadata.is_table, "heading_path": c.metadata.heading_path})


def ingest_bytes(ctx: RequestContext, file_bytes: bytes, filename: str, content_type: str,
                 collection_id: Optional[str] = None, visibility: str = "workspace",
                 allowed_roles: Optional[List[str]] = None) -> DocumentStatus:
    """Synchronous ingestion pipeline (parse → chunk → embed → index → persist)."""
    doc_id = str(uuid.uuid4())
    digest = hashlib.sha256(file_bytes).hexdigest()
    with session_scope() as s:
        if collection_id:
            col = s.get(Collection, collection_id)
            if col is None or col.workspace_id != ctx.workspace_id:
                raise HTTPException(status_code=404, detail="Collection not found")
        s.add(Document(id=doc_id, workspace_id=ctx.workspace_id, uploaded_by=ctx.user_id, name=filename,
                       file_type=content_type, status="parsing", content_hash=digest, visibility=visibility,
                       allowed_roles=allowed_roles or []))
        if collection_id:
            s.flush()
            s.add(DocumentCollection(document_id=doc_id, collection_id=collection_id))
    try:
        parsed = asyncio.run(parse_document(file_bytes, filename, content_type))
        parsed.id = doc_id
        children, parents = chunk_document(parsed, embedder=None)
        embeddings = []
        if children:
            try:
                embeddings = embedder.embed_texts([c.text for c in children])
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Embedding failed: {e}, indexing without embeddings")
        hybrid_index.add_chunks(children, embeddings or None, extra_metadata={"workspace_id": ctx.workspace_id})
        with session_scope() as s:
            for p in parents:
                s.add(_row(p, ctx.workspace_id, doc_id, "parent"))
            for c in children:
                s.add(_row(c, ctx.workspace_id, doc_id, "child"))
            d = s.get(Document, doc_id)
            d.status, d.page_count, d.chunk_count = "indexed", parsed.page_count, len(children)
            d.token_count = sum(c.token_count for c in children)
            d.indexed_at = utcnow()
            s.flush()
            out = _status(d)
        audit(ctx, "document.upload", "document", doc_id, name=filename, chunks=len(children))
        return out
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.error(f"Document processing failed: {e}")
        with session_scope() as s:
            d = s.get(Document, doc_id)
            d.status, d.error = "error", str(e)[:500]
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")


@router.post("/upload", response_model=DocumentStatus)
async def upload_document(file: UploadFile = File(...), collection_id: Optional[str] = Form(default=None),
                          ctx: RequestContext = Depends(require_role("editor"))):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")
    return await asyncio.to_thread(ingest_bytes, ctx, data, file.filename or "unknown",
                                   file.content_type or "application/octet-stream", collection_id)


@router.get("/", response_model=List[DocumentStatus])
async def list_documents(collection_id: Optional[str] = None, ctx: RequestContext = Depends(get_context)):
    from app.services.retrieval import ToolContext, accessible_documents
    tctx = ToolContext(ctx.organization_id, ctx.workspace_id, ctx.user_id, ctx.role,
                       (collection_id,) if collection_id else ())
    allowed = set(accessible_documents(tctx))
    with session_scope() as s:
        docs = s.scalars(select(Document).where(Document.workspace_id == ctx.workspace_id)
                         .order_by(Document.created_at.desc())).all()
        return [_status(d) for d in docs if d.id in allowed]


@router.get("/stats/summary")
async def get_stats(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        q = select(func.count(Document.id), func.coalesce(func.sum(Document.token_count), 0)).where(
            Document.workspace_id == ctx.workspace_id)
        total, tokens = s.execute(q).one()
        indexed = s.scalar(select(func.count(Document.id)).where(
            Document.workspace_id == ctx.workspace_id, Document.status == "indexed"))
    return {"total_documents": total, "total_chunks": hybrid_index.get_chunk_count({"workspace_id": ctx.workspace_id}),
            "total_tokens": int(tokens), "indexed_documents": indexed}


@router.get("/{doc_id}", response_model=DocumentDetail)
async def get_document(doc_id: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        d = _get_doc(s, ctx, doc_id)
        rows = s.scalars(select(ChunkRow).where(ChunkRow.document_id == doc_id).order_by(ChunkRow.chunk_index)).all()

        def to_chunk(r: ChunkRow) -> Chunk:
            return Chunk(id=r.id, text=r.text, token_count=r.token_count, metadata=ChunkMetadata(
                source_doc_id=doc_id, source_doc_name=d.name, section_title=r.section_title,
                page_number=r.page_number, parent_chunk_id=r.parent_id, chunk_index=r.chunk_index,
                is_table=bool((r.meta or {}).get("is_table"))))
        return DocumentDetail(document=_status(d), chunks=[to_chunk(r) for r in rows if r.kind == "child"],
                              parent_chunks=[to_chunk(r) for r in rows if r.kind == "parent"])


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        d = _get_doc(s, ctx, doc_id)
        s.delete(d)
    removed = hybrid_index.remove_document(doc_id, workspace_id=ctx.workspace_id)
    audit(ctx, "document.delete", "document", doc_id, chunks_removed=removed)
    return {"deleted": True, "chunks_removed": removed}


class AccessUpdate(BaseModel):
    visibility: str = "workspace"
    allowed_roles: List[str] = []


@router.put("/{doc_id}/access")
async def update_access(doc_id: str, body: AccessUpdate, ctx: RequestContext = Depends(require_role("admin"))):
    if body.visibility not in ("workspace", "restricted"):
        raise HTTPException(status_code=422, detail="visibility must be 'workspace' or 'restricted'")
    with session_scope() as s:
        d = _get_doc(s, ctx, doc_id)
        d.visibility, d.allowed_roles = body.visibility, body.allowed_roles
    audit(ctx, "document.access", "document", doc_id, **body.model_dump())
    return {"updated": True}
