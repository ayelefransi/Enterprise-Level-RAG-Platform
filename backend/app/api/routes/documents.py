"""Document management API routes."""

import logging
import uuid
from typing import List
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.document import DocumentStatus, DocumentDetail, Chunk
from app.core.parser import parse_document
from app.core.chunker import chunk_document
from app.core.embedder import embedder
from app.core.indexer import hybrid_index

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])

# In-memory document store (persisted via ChromaDB + BM25 for chunks)
_documents: dict = {}  # doc_id -> DocumentStatus
_doc_chunks: dict = {}  # doc_id -> {children: [], parents: []}


@router.post("/upload", response_model=DocumentStatus)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document through the full ingestion pipeline."""
    doc_id = str(uuid.uuid4())
    filename = file.filename or "unknown"
    content_type = file.content_type or "application/octet-stream"

    logger.info(f"Uploading document: {filename} ({content_type})")

    doc_status = DocumentStatus(
        id=doc_id,
        name=filename,
        file_type=content_type,
        status="parsing",
    )
    _documents[doc_id] = doc_status

    try:
        # --- Stage 1: Parse ---
        file_bytes = await file.read()
        parsed_doc = await parse_document(file_bytes, filename, content_type)
        parsed_doc.id = doc_id

        doc_status.status = "chunking"
        doc_status.page_count = parsed_doc.page_count

        # --- Stage 2: Chunk ---
        child_chunks, parent_chunks = chunk_document(parsed_doc, embedder=None)
        doc_status.status = "embedding"
        doc_status.chunk_count = len(child_chunks)

        # --- Stage 3: Embed ---
        chunk_texts = [c.text for c in child_chunks]
        embeddings = []
        if chunk_texts:
            try:
                embeddings = embedder.embed_texts(chunk_texts)
            except Exception as e:
                logger.warning(f"Embedding failed: {e}, indexing without embeddings")

        # --- Stage 4: Index ---
        doc_status.status = "indexing"
        hybrid_index.add_chunks(child_chunks, embeddings if embeddings else None)

        doc_status.status = "indexed"
        doc_status.token_count = sum(c.token_count for c in child_chunks)
        doc_status.indexed_at = datetime.utcnow().isoformat()

        # Store chunks for detail view
        _doc_chunks[doc_id] = {
            "children": child_chunks,
            "parents": parent_chunks,
        }

        logger.info(f"Document indexed: {filename}, {len(child_chunks)} chunks")
        return doc_status

    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        doc_status.status = "error"
        doc_status.error = str(e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/", response_model=List[DocumentStatus])
async def list_documents():
    """List all uploaded documents."""
    return list(_documents.values())


@router.get("/{doc_id}", response_model=DocumentDetail)
async def get_document(doc_id: str):
    """Get document details including chunks."""
    if doc_id not in _documents:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks_data = _doc_chunks.get(doc_id, {"children": [], "parents": []})

    return DocumentDetail(
        document=_documents[doc_id],
        chunks=chunks_data["children"],
        parent_chunks=chunks_data["parents"],
    )


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its chunks from all indexes."""
    if doc_id not in _documents:
        raise HTTPException(status_code=404, detail="Document not found")

    removed = hybrid_index.remove_document(doc_id)
    del _documents[doc_id]
    _doc_chunks.pop(doc_id, None)

    logger.info(f"Deleted document {doc_id}, removed {removed} chunks")
    return {"deleted": True, "chunks_removed": removed}


@router.get("/stats/summary")
async def get_stats():
    """Get overall knowledge base statistics."""
    return {
        "total_documents": len(_documents),
        "total_chunks": hybrid_index.get_chunk_count(),
        "total_tokens": sum(d.token_count for d in _documents.values()),
        "indexed_documents": sum(1 for d in _documents.values() if d.status == "indexed"),
    }
