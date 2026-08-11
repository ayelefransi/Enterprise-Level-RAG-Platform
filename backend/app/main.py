"""FastAPI application entry point.

Wires up all routes, CORS, WebSocket, and middleware.
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.documents import router as documents_router
from app.api.routes.query import router as query_router
from app.api.routes.settings import router as settings_router
from app.api.routes.eval import router as eval_router
from app.api.websocket import websocket_endpoint

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    logger.info("🚀 RAG Platform backend starting...")

    # Ensure data directories exist
    os.makedirs("./data/chroma", exist_ok=True)
    os.makedirs("./data/bm25", exist_ok=True)

    # Initialize hybrid index (lazy, but trigger it)
    from app.core.indexer import hybrid_index
    hybrid_index._ensure_initialized()
    logger.info(f"Hybrid index ready: {hybrid_index.get_chunk_count()} chunks")

    # Log provider status
    from app.providers.router import llm_router
    available = llm_router.get_available_providers()
    logger.info(f"Available LLM providers: {available or 'None (add API keys in Settings)'}")

    yield

    logger.info("RAG Platform backend shutting down")


app = FastAPI(
    title="RAG Platform API",
    description="Next-Level RAG Platform with full pipeline transparency",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REST routes
app.include_router(documents_router)
app.include_router(query_router)
app.include_router(settings_router)
app.include_router(eval_router)

# WebSocket
app.websocket("/ws")(websocket_endpoint)


@app.get("/")
async def root():
    return {
        "name": "RAG Platform API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/api/health")
async def health():
    from app.core.indexer import hybrid_index
    from app.providers.router import llm_router

    return {
        "status": "healthy",
        "chunks_indexed": hybrid_index.get_chunk_count(),
        "providers_available": llm_router.get_available_providers(),
    }
