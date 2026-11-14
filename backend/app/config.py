"""RAG Platform Configuration — every pipeline stage is toggleable."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class PipelineConfig(BaseSettings):
    """All pipeline stage toggles. Changed via Settings UI, persisted in DB."""

    # --- Retrieval toggles ---
    hybrid_search_enabled: bool = True
    reranking_enabled: bool = True
    mmr_diversity_enabled: bool = True
    context_compression_enabled: bool = True
    groundedness_check_enabled: bool = True
    agentic_mode_enabled: bool = False
    query_rewriting_enabled: bool = True

    # --- Retrieval parameters ---
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rerank_top_k: int = 8
    final_top_k: int = 5
    mmr_lambda: float = 0.7
    rrf_k: int = 60  # RRF constant
    max_agentic_hops: int = 3

    # --- Chunking parameters ---
    chunk_size: int = 512
    chunk_overlap_pct: float = 0.12  # 12% overlap
    semantic_threshold: float = 0.5  # cosine similarity drop threshold

    # --- Embedding ---
    embedding_mode: str = Field(default="api", description="'api' or 'local'")
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    # --- Generation ---
    temperature: float = 0.3
    max_output_tokens: int = 2048

    class Config:
        env_prefix = ""


class AppSettings(BaseSettings):
    """Application-level settings."""

    # API keys
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    huggingface_api_key: str = Field(default="", alias="HUGGINGFACE_API_KEY")

    # Provider priority (ordered list)
    provider_priority: List[str] = ["gemini", "groq", "openrouter", "huggingface"]

    # Storage
    chroma_persist_dir: str = Field(default="./data/chroma", alias="CHROMA_PERSIST_DIR")
    sqlite_db_path: str = Field(default="./data/rag_platform.db", alias="SQLITE_DB_PATH")
    bm25_persist_dir: str = Field(default="./data/bm25", alias="BM25_PERSIST_DIR")

    # Embedding: "api" (HF Inference), "local" (sentence-transformers), "hashing" (offline, deterministic)
    embedding_mode: str = Field(default="api", alias="EMBEDDING_MODE")

    # Persistence: PostgreSQL in production, SQLite fallback for dev/tests
    database_url: str = Field(default="sqlite:///./data/rag_platform.db", alias="DATABASE_URL")
    # Optional Redis for short-term memory + caches (in-process TTL store when unset)
    redis_url: str = Field(default="", alias="REDIS_URL")
    # Vector store adapter: "chroma" | "pgvector" | "memory"
    vector_backend: str = Field(default="chroma", alias="VECTOR_BACKEND")

    # Auth: "dev" (headers / seeded default tenant) or "token" (hashed bearer tokens)
    auth_mode: str = Field(default="dev", alias="AUTH_MODE")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
        alias="CORS_ORIGINS",
    )

    # OpenTelemetry: set OTEL_EXPORTER_OTLP_ENDPOINT to export spans
    otel_endpoint: str = Field(default="", alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    otel_service_name: str = Field(default="rag-agent-platform", alias="OTEL_SERVICE_NAME")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        populate_by_name = True


# Global singletons
settings = AppSettings()
pipeline_config = PipelineConfig()
