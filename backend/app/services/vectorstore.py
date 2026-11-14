"""Dense vector store adapters: ChromaDB, PostgreSQL/pgvector, in-memory.

All adapters share one contract. ``where`` is a flat dict ANDed together;
a list value means "field IN values". Tenant filters are always passed by
the retrieval service, never by agents.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

Hit = Tuple[str, float, str, Dict[str, Any]]  # (id, similarity, text, metadata)
Where = Optional[Dict[str, Any]]


def _matches(meta: Dict[str, Any], where: Where) -> bool:
    if not where:
        return True
    for key, val in where.items():
        got = meta.get(key)
        if isinstance(val, (list, tuple, set)):
            if got not in val:
                return False
        elif got != val:
            return False
    return True


class VectorStore(ABC):
    name = "base"

    @abstractmethod
    def upsert(self, ids: Sequence[str], texts: Sequence[str], metadatas: Sequence[Dict[str, Any]],
               embeddings: Optional[Sequence[Sequence[float]]] = None) -> None: ...

    @abstractmethod
    def query(self, embedding: Optional[Sequence[float]], text: str, top_k: int, where: Where = None) -> List[Hit]: ...

    @abstractmethod
    def delete(self, where: Dict[str, Any]) -> int: ...

    @abstractmethod
    def get(self, ids: Sequence[str]) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def count(self, where: Where = None) -> int: ...

    def update_metadata(self, ids: Sequence[str], metadatas: Sequence[Dict[str, Any]]) -> None:
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    """Exact cosine search over numpy arrays. Tests and small offline deployments."""
    name = "memory"

    def __init__(self):
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def upsert(self, ids, texts, metadatas, embeddings=None):
        with self._lock:
            for i, cid in enumerate(ids):
                emb = np.asarray(embeddings[i], dtype=np.float32) if embeddings else None
                self._rows[cid] = {"text": texts[i], "metadata": dict(metadatas[i]), "embedding": emb}

    def query(self, embedding, text, top_k, where=None):
        if embedding is None or not len(embedding):
            return []
        q = np.asarray(embedding, dtype=np.float32)
        qn = float(np.linalg.norm(q)) or 1.0
        scored = []
        with self._lock:
            for cid, row in self._rows.items():
                emb = row["embedding"]
                if emb is None or not _matches(row["metadata"], where):
                    continue
                sim = float(emb @ q) / ((float(np.linalg.norm(emb)) or 1.0) * qn)
                scored.append((cid, sim, row["text"], row["metadata"]))
        scored.sort(key=lambda h: h[1], reverse=True)
        return scored[:top_k]

    def delete(self, where):
        with self._lock:
            doomed = [cid for cid, r in self._rows.items() if _matches(r["metadata"], where)]
            for cid in doomed:
                del self._rows[cid]
        return len(doomed)

    def get(self, ids):
        return [{"id": i, "text": self._rows[i]["text"], "metadata": self._rows[i]["metadata"]}
                for i in ids if i in self._rows]

    def count(self, where=None):
        return sum(1 for r in self._rows.values() if _matches(r["metadata"], where))

    def update_metadata(self, ids, metadatas):
        with self._lock:
            for cid, meta in zip(ids, metadatas):
                if cid in self._rows:
                    self._rows[cid]["metadata"].update(meta)


class ChromaVectorStore(VectorStore):
    name = "chroma"

    def __init__(self, persist_dir: str, collection: str = "rag_chunks"):
        import chromadb
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    @staticmethod
    def _where(where: Where):
        if not where:
            return None
        clauses = [{k: {"$in": list(v)}} if isinstance(v, (list, tuple, set)) else {k: v} for k, v in where.items()]
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    @staticmethod
    def _clean(meta: Dict[str, Any]) -> Dict[str, Any]:
        # Chroma accepts only scalar metadata values
        out = {}
        for k, v in meta.items():
            if v is None:
                continue
            out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
        return out

    def upsert(self, ids, texts, metadatas, embeddings=None):
        kwargs = dict(ids=list(ids), documents=list(texts), metadatas=[self._clean(m) for m in metadatas])
        if embeddings:
            kwargs["embeddings"] = [list(e) for e in embeddings]
        self._col.upsert(**kwargs)

    def query(self, embedding, text, top_k, where=None):
        n = self.count(where)
        if n == 0:
            return []
        kwargs = dict(n_results=min(top_k, n), where=self._where(where),
                      include=["documents", "metadatas", "distances"])
        if embedding is not None and len(embedding):
            kwargs["query_embeddings"] = [list(embedding)]
        else:
            kwargs["query_texts"] = [text]   # collection's default embedding function
        res = self._col.query(**kwargs)
        return [(res["ids"][0][i], 1.0 - float(res["distances"][0][i]), res["documents"][0][i], res["metadatas"][0][i])
                for i in range(len(res["ids"][0]))]

    def delete(self, where):
        got = self._col.get(where=self._where(where))
        if got["ids"]:
            self._col.delete(ids=got["ids"])
        return len(got["ids"])

    def get(self, ids):
        if not ids:
            return []
        res = self._col.get(ids=list(ids), include=["documents", "metadatas"])
        return [{"id": res["ids"][i], "text": res["documents"][i], "metadata": res["metadatas"][i]}
                for i in range(len(res["ids"]))]

    def count(self, where=None):
        if not where:
            return self._col.count()
        return len(self._col.get(where=self._where(where), include=[])["ids"])

    def all_ids_missing(self, field: str) -> List[Tuple[str, Dict[str, Any]]]:
        res = self._col.get(include=["metadatas"])
        return [(res["ids"][i], res["metadatas"][i]) for i in range(len(res["ids"]))
                if field not in (res["metadatas"][i] or {})]

    def update_metadata(self, ids, metadatas):
        current = {r["id"]: r["metadata"] for r in self.get(ids)}
        merged = [self._clean({**current.get(i, {}), **m}) for i, m in zip(ids, metadatas)]
        self._col.update(ids=list(ids), metadatas=merged)


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector. Table is created on first use (requires the `vector` extension)."""
    name = "pgvector"

    def __init__(self, engine, dim: int, table: str = "chunk_embeddings"):
        from sqlalchemy import text as sql
        self._engine = engine
        self._table = table
        self._dim = dim
        with engine.begin() as conn:
            conn.execute(sql("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(sql(
                f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, text TEXT NOT NULL, "
                f"metadata JSONB NOT NULL DEFAULT '{{}}', embedding vector({dim}))"))
            conn.execute(sql(f"CREATE INDEX IF NOT EXISTS ix_{table}_ws ON {table} ((metadata->>'workspace_id'))"))
            conn.execute(sql(f"CREATE INDEX IF NOT EXISTS ix_{table}_hnsw ON {table} "
                             f"USING hnsw (embedding vector_cosine_ops)"))

    def _where_sql(self, where: Where):
        clauses, params = [], {}
        for i, (k, v) in enumerate((where or {}).items()):
            if isinstance(v, (list, tuple, set)):
                clauses.append(f"metadata->>:k{i} = ANY(:v{i})")
                params[f"v{i}"] = [str(x) for x in v]
            else:
                clauses.append(f"metadata->>:k{i} = :v{i}")
                params[f"v{i}"] = str(v)
            params[f"k{i}"] = k
        return (" AND ".join(clauses) or "TRUE"), params

    def upsert(self, ids, texts, metadatas, embeddings=None):
        import json
        from sqlalchemy import text as sql
        with self._engine.begin() as conn:
            for i, cid in enumerate(ids):
                conn.execute(sql(
                    f"INSERT INTO {self._table} (id, text, metadata, embedding) VALUES (:id, :t, CAST(:m AS JSONB), "
                    f"CAST(:e AS vector)) ON CONFLICT (id) DO UPDATE SET text=EXCLUDED.text, "
                    f"metadata=EXCLUDED.metadata, embedding=EXCLUDED.embedding"),
                    {"id": cid, "t": texts[i], "m": json.dumps(metadatas[i], default=str),
                     "e": str(list(embeddings[i])) if embeddings else None})

    def query(self, embedding, text, top_k, where=None):
        from sqlalchemy import text as sql
        if embedding is None or not len(embedding):
            return []
        cond, params = self._where_sql(where)
        params.update({"q": str(list(embedding)), "k": top_k})
        with self._engine.connect() as conn:
            rows = conn.execute(sql(
                f"SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS sim, text, metadata FROM {self._table} "
                f"WHERE embedding IS NOT NULL AND {cond} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"), params)
            return [(r[0], float(r[1]), r[2], dict(r[3])) for r in rows]

    def delete(self, where):
        from sqlalchemy import text as sql
        cond, params = self._where_sql(where)
        with self._engine.begin() as conn:
            return conn.execute(sql(f"DELETE FROM {self._table} WHERE {cond}"), params).rowcount

    def get(self, ids):
        from sqlalchemy import text as sql
        with self._engine.connect() as conn:
            rows = conn.execute(sql(f"SELECT id, text, metadata FROM {self._table} WHERE id = ANY(:ids)"),
                                {"ids": list(ids)})
            return [{"id": r[0], "text": r[1], "metadata": dict(r[2])} for r in rows]

    def count(self, where=None):
        from sqlalchemy import text as sql
        cond, params = self._where_sql(where)
        with self._engine.connect() as conn:
            return int(conn.execute(sql(f"SELECT count(*) FROM {self._table} WHERE {cond}"), params).scalar())


def embedding_space(mode: str) -> Tuple[str, int]:
    """Collection/table suffix and dimension per embedding space.

    Vectors from different embedding models must never share an index (the
    dimensions or the geometry differ), so each space gets its own collection.
    The legacy collection name is kept for the default bge model.
    """
    if mode == "hashing":
        from app.core.embedder import HASHING_DIM
        return "_hashing", HASHING_DIM
    return "", 1024


def make_vector_store(backend: str, persist_dir: str, dim: Optional[int] = None) -> Optional[VectorStore]:
    from app.config import settings
    suffix, space_dim = embedding_space(settings.embedding_mode)
    try:
        if backend == "memory":
            return InMemoryVectorStore()
        if backend == "pgvector":
            from app.db.session import get_engine
            return PgVectorStore(get_engine(), dim=dim or space_dim, table=f"chunk_embeddings{suffix}")
        return ChromaVectorStore(persist_dir, collection=f"rag_chunks{suffix}")
    except Exception as e:  # noqa: BLE001
        logger.error(f"Vector store '{backend}' unavailable ({e}); dense search disabled")
        return None
