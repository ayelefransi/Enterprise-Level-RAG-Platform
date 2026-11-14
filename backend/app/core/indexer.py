"""Hybrid index: dense vector store adapter (Chroma / pgvector / memory) + BM25.

Both indexes are updated together on document add/remove. BM25 is kept as
one index per workspace so term statistics never mix across tenants.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.models.document import Chunk
from app.services.vectorstore import VectorStore, _matches, make_vector_store

logger = logging.getLogger(__name__)

LEGACY_WORKSPACE = "__legacy__"   # chunks indexed before tenancy existed (backfilled at startup)


class _BM25Shard:
    def __init__(self):
        self.entries: List[Dict[str, Any]] = []
        self.bm25 = None

    def rebuild(self):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([e["tokens"] for e in self.entries]) if self.entries else None


class HybridIndex:
    """Manages both dense and sparse (BM25) indexes."""

    def __init__(self, store: Optional[VectorStore] = None, persist_dir: Optional[str] = None):
        self._store = store
        self._persist_dir = persist_dir
        self._shards: Dict[str, _BM25Shard] = {}
        self._initialized = store is not None
        self._lock = threading.RLock()
        self.version = 0  # bumped on every mutation → retrieval cache invalidation

    # ------------------------------------------------------------ lifecycle
    def _ensure_initialized(self):
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            os.makedirs(settings.chroma_persist_dir, exist_ok=True)
            self._store = make_vector_store(settings.vector_backend, settings.chroma_persist_dir)
            self._persist_dir = self._persist_dir or settings.bm25_persist_dir
            self._load_bm25()
            self._initialized = True
            logger.info(f"Hybrid index ready (vector={getattr(self._store, 'name', 'none')}, "
                        f"bm25 shards={len(self._shards)})")

    def reset(self, store: Optional[VectorStore], persist_dir: Optional[str] = None):
        """Swap backing stores (tests)."""
        with self._lock:
            self._store = store
            self._persist_dir = persist_dir
            self._shards = {}
            self._initialized = True
            self.version += 1

    @property
    def store(self) -> Optional[VectorStore]:
        self._ensure_initialized()
        return self._store

    # ------------------------------------------------------------ writes
    def add_chunks(self, chunks: List[Chunk], embeddings: Optional[List[List[float]]] = None,
                   extra_metadata: Optional[Dict[str, Any]] = None) -> int:
        self._ensure_initialized()
        if not chunks:
            return 0
        extra = extra_metadata or {}
        ws = extra.get("workspace_id", LEGACY_WORKSPACE)
        metas = []
        for c in chunks:
            m = {
                "source_doc_id": c.metadata.source_doc_id,
                "source_doc_name": c.metadata.source_doc_name,
                "section_title": c.metadata.section_title or "",
                "page_number": c.metadata.page_number or 0,
                "parent_chunk_id": c.metadata.parent_chunk_id or "",
                "doc_type": c.metadata.doc_type,
                "is_table": c.metadata.is_table,
                "chunk_index": c.metadata.chunk_index,
                **extra,
            }
            m["workspace_id"] = ws
            metas.append(m)

        with self._lock:
            if self._store is not None:
                try:
                    self._store.upsert([c.id for c in chunks], [c.text for c in chunks], metas,
                                       embeddings if embeddings else None)
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Vector upsert failed: {e}")
            shard = self._shards.setdefault(ws, _BM25Shard())
            existing = {e["chunk_id"] for e in shard.entries}
            for c, m in zip(chunks, metas):
                if c.id in existing:
                    shard.entries = [e for e in shard.entries if e["chunk_id"] != c.id]
                shard.entries.append({"chunk_id": c.id, "tokens": _tokenize(c.text), "text": c.text, "metadata": m})
            shard.rebuild()
            self._persist_bm25()
            self.version += 1
        return len(chunks)

    def remove_document(self, doc_id: str, workspace_id: Optional[str] = None) -> int:
        self._ensure_initialized()
        removed = 0
        with self._lock:
            where = {"source_doc_id": doc_id}
            if workspace_id:
                where["workspace_id"] = workspace_id
            if self._store is not None:
                try:
                    removed = self._store.delete(where)
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Vector delete failed: {e}")
            bm25_removed = 0
            for ws, shard in self._shards.items():
                if workspace_id and ws != workspace_id:
                    continue
                before = len(shard.entries)
                shard.entries = [e for e in shard.entries if e["metadata"].get("source_doc_id") != doc_id]
                if len(shard.entries) != before:
                    bm25_removed += before - len(shard.entries)
                    shard.rebuild()
            if bm25_removed:
                self._persist_bm25()
            self.version += 1
        return max(removed, bm25_removed)

    def backfill_workspace(self, workspace_id: str) -> int:
        """Assign pre-tenancy chunks to a workspace (one-time migration at startup)."""
        self._ensure_initialized()
        moved = 0
        with self._lock:
            legacy = self._shards.pop(LEGACY_WORKSPACE, None)
            # chunks from the old pickle had no workspace field at all
            for ws in [k for k in self._shards if k in ("", None)]:
                legacy = legacy or _BM25Shard()
                legacy.entries.extend(self._shards.pop(ws).entries)
            if legacy and legacy.entries:
                target = self._shards.setdefault(workspace_id, _BM25Shard())
                for e in legacy.entries:
                    e["metadata"]["workspace_id"] = workspace_id
                target.entries.extend(legacy.entries)
                target.rebuild()
                moved = len(legacy.entries)
                self._persist_bm25()
            store = self._store
            if store is not None and hasattr(store, "all_ids_missing"):
                try:
                    missing = store.all_ids_missing("workspace_id")
                    if missing:
                        store.update_metadata([i for i, _ in missing], [{"workspace_id": workspace_id}] * len(missing))
                        moved = max(moved, len(missing))
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Vector metadata backfill skipped: {e}")
            if moved:
                self.version += 1
                logger.info(f"Backfilled {moved} legacy chunks into workspace {workspace_id}")
        return moved

    # ------------------------------------------------------------ reads
    def search_dense(self, query_embedding: Optional[List[float]], top_k: int = 30,
                     where: Optional[Dict[str, Any]] = None, query_text: str = "") -> List[Tuple[str, float, str, Dict]]:
        self._ensure_initialized()
        if self._store is None:
            return []
        try:
            return self._store.query(query_embedding, query_text, top_k, where)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Dense query failed: {e}")
            return []

    def search_sparse(self, query: str, top_k: int = 30,
                      where: Optional[Dict[str, Any]] = None) -> List[Tuple[str, float, str, Dict]]:
        self._ensure_initialized()
        tokens = _tokenize(query)
        if not tokens:
            return []
        ws_filter = (where or {}).get("workspace_id")
        rest = {k: v for k, v in (where or {}).items() if k != "workspace_id"}
        shards = ([self._shards.get(ws_filter)] if ws_filter else list(self._shards.values()))
        hits = []
        for shard in shards:
            if shard is None or shard.bm25 is None:
                continue
            scores = shard.bm25.get_scores(tokens)
            for idx in scores.argsort()[::-1]:
                if scores[idx] <= 0 or len(hits) >= top_k * 4:
                    break
                e = shard.entries[idx]
                if _matches(e["metadata"], rest):
                    hits.append((e["chunk_id"], float(scores[idx]), e["text"], e["metadata"]))
        hits.sort(key=lambda h: h[1], reverse=True)
        return hits[:top_k]

    def get_chunk_count(self, where: Optional[Dict[str, Any]] = None) -> int:
        self._ensure_initialized()
        if self._store is not None:
            try:
                return self._store.count(where)
            except Exception:  # noqa: BLE001
                pass
        return sum(len(s.entries) for s in self._shards.values())

    def get_chunks_by_ids(self, chunk_ids: List[str], workspace_id: Optional[str] = None) -> List[Dict]:
        self._ensure_initialized()
        found: Dict[str, Dict] = {}
        for shard_ws, shard in self._shards.items():
            if workspace_id and shard_ws != workspace_id:
                continue
            for e in shard.entries:
                if e["chunk_id"] in chunk_ids:
                    found[e["chunk_id"]] = {"id": e["chunk_id"], "text": e["text"], "metadata": e["metadata"]}
        missing = [c for c in chunk_ids if c not in found]
        if missing and self._store is not None:
            for r in self._store.get(missing):
                if not workspace_id or r["metadata"].get("workspace_id") == workspace_id:
                    found[r["id"]] = r
        return [found[c] for c in chunk_ids if c in found]

    def workspace_chunks(self, workspace_id: str) -> List[Dict[str, Any]]:
        shard = self._shards.get(workspace_id)
        return [] if shard is None else [{"id": e["chunk_id"], "text": e["text"], "metadata": e["metadata"]}
                                          for e in shard.entries]

    # ------------------------------------------------------------ persistence
    def _persist_bm25(self):
        if not self._persist_dir:
            return
        os.makedirs(self._persist_dir, exist_ok=True)
        path = os.path.join(self._persist_dir, "bm25_corpus.json")
        try:
            data = {ws: [{k: e[k] for k in ("chunk_id", "text", "metadata")} for e in s.entries]
                    for ws, s in self._shards.items()}
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, default=str)
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001
            logger.error(f"BM25 persistence failed: {e}")

    def _load_bm25(self):
        json_path = os.path.join(self._persist_dir, "bm25_corpus.json")
        legacy_path = os.path.join(self._persist_dir, "bm25_corpus.pkl")
        try:
            if os.path.exists(json_path):
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
                for ws, entries in data.items():
                    shard = self._shards.setdefault(ws, _BM25Shard())
                    for e in entries:
                        e["tokens"] = _tokenize(e["text"])
                        shard.entries.append(e)
            elif os.path.exists(legacy_path):
                # one-time migration from the pre-tenancy pickle written by this app
                with open(legacy_path, "rb") as f:
                    entries = pickle.load(f)  # noqa: S301 — local file produced by this service
                shard = self._shards.setdefault(LEGACY_WORKSPACE, _BM25Shard())
                for e in entries:
                    e.setdefault("metadata", {})["workspace_id"] = LEGACY_WORKSPACE
                    shard.entries.append(e)
            for s in self._shards.values():
                s.rebuild()
        except Exception as e:  # noqa: BLE001
            logger.error(f"BM25 load failed: {e}")
            self._shards = {}


def _tokenize(text: str) -> List[str]:
    """Lowercased word tokens with light suffix stripping (passwords → password)."""
    from app.services.scoring import _stem
    return [_stem(t) for t in re.findall(r"\b\w+\b", text.lower())]


hybrid_index = HybridIndex()
