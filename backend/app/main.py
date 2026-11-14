"""FastAPI application entry point.

Wires up routes, CORS, correlation-id middleware, WebSocket, DB bootstrap
and the one-time migration of pre-tenancy index data.
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.agents import router as agents_router
from app.api.routes.documents import router as documents_router
from app.api.routes.eval import router as eval_router
from app.api.routes.query import router as query_router
from app.api.routes.settings import router as settings_router
from app.api.routes.workspace import router as workspace_router
from app.api.websocket import websocket_endpoint
from app.config import settings
from app.services.tracing import configure_logging, correlation_id_var, setup_tracing

configure_logging(json_logs=os.getenv("LOG_FORMAT", "text") == "json")
logger = logging.getLogger(__name__)


def sync_agent_registry() -> None:
    from app.agents.registry import AGENT_SPECS
    from app.db.models import Agent
    from app.db.session import session_scope
    with session_scope() as s:
        for spec in AGENT_SPECS.values():
            row = s.get(Agent, spec.id) or Agent(id=spec.id)
            row.name, row.responsibility, row.optional = spec.name, spec.responsibility, spec.optional
            row.spec = spec.model_dump()
            s.merge(row)


def migrate_legacy_index(workspace_id: str) -> int:
    """Pre-tenancy chunks → default workspace, with Document rows so ACL checks can see them."""
    from sqlalchemy import select
    from app.core.indexer import hybrid_index
    from app.db.models import Document
    from app.db.session import session_scope
    moved = hybrid_index.backfill_workspace(workspace_id)
    docs = {}
    for c in hybrid_index.workspace_chunks(workspace_id):
        m = c["metadata"]
        if m.get("source_doc_id"):
            d = docs.setdefault(m["source_doc_id"], {"name": m.get("source_doc_name", "legacy"), "chunks": 0})
            d["chunks"] += 1
    with session_scope() as s:
        existing = set(s.scalars(select(Document.id).where(Document.id.in_(list(docs)))).all()) if docs else set()
        for did, info in docs.items():
            if did not in existing:
                s.add(Document(id=did, workspace_id=workspace_id, name=info["name"], status="indexed",
                               chunk_count=info["chunks"], file_type="legacy"))
    return moved


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Multi-agent RAG platform starting...")
    os.makedirs("./data/chroma", exist_ok=True)
    os.makedirs("./data/bm25", exist_ok=True)
    logger.info(f"Tracing: {setup_tracing()}")

    from app.db.session import init_db, seed_default_tenant
    init_db()
    tenant = seed_default_tenant()
    sync_agent_registry()

    from app.core.indexer import hybrid_index
    hybrid_index._ensure_initialized()
    moved = migrate_legacy_index(tenant["workspace_id"])
    if moved:
        logger.info(f"Migrated {moved} legacy chunks into the default workspace")

    from app.services.memory import purge_expired
    purged = purge_expired()
    if purged:
        logger.info(f"Purged {purged} expired memory records")

    from app.providers.router import llm_router
    available = llm_router.get_available_providers()
    logger.info(f"Available LLM providers: {available or 'None (add API keys in Settings)'}")
    yield
    logger.info("RAG Platform backend shutting down")


app = FastAPI(
    title="Multi-Agent RAG Platform API",
    description="Supervisor-orchestrated multi-agent RAG with full execution transparency",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Correlation-ID", "X-Run-ID"],
)


@app.middleware("http")
async def correlation_middleware(request: Request, call_next):
    corr = request.headers.get("x-correlation-id") or uuid.uuid4().hex
    request.state.correlation_id = corr
    token = correlation_id_var.set(corr)
    try:
        response = await call_next(request)
    finally:
        correlation_id_var.reset(token)
    response.headers.setdefault("X-Correlation-ID", corr)
    return response


app.include_router(documents_router)
app.include_router(query_router)
app.include_router(settings_router)
app.include_router(eval_router)
app.include_router(agents_router)
app.include_router(workspace_router)
app.websocket("/ws")(websocket_endpoint)


@app.get("/")
async def root():
    return {"name": "Multi-Agent RAG Platform API", "version": "2.0.0", "docs": "/docs"}


@app.get("/api/health")
async def health():
    from app.core.indexer import hybrid_index
    from app.providers.router import llm_router
    db_ok = True
    try:
        from sqlalchemy import text
        from app.db.session import get_engine
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        db_ok = False
    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "ok" if db_ok else "unreachable",
        "vector_backend": getattr(hybrid_index.store, "name", "none"),
        "chunks_indexed": hybrid_index.get_chunk_count(),
        "providers_available": llm_router.get_available_providers(),
    }
