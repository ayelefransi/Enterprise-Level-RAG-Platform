"""Hybrid index: ChromaDB (dense) + BM25 (sparse).

Both indexes are updated together on document add/remove.
"""

import json
import os
import logging
import pickle
from typing import List, Optional, Dict, Tuple
from pathlib import Path

from app.models.document import Chunk
from app.config import settings

logger = logging.getLogger(__name__)

# BM25 index stored in memory + persisted to disk
_bm25_index = None
_bm25_corpus: List[Dict] = []  # [{chunk_id, tokens, text, metadata}]


class HybridIndex:
    """Manages both dense (ChromaDB) and sparse (BM25) indexes."""

    def __init__(self):
        self._chroma_client = None
        self._collection = None
        self._bm25 = None
        self._bm25_corpus: List[Dict] = []
        self._initialized = False

    def _ensure_initialized(self):
        """Lazy initialization of indexes."""
        if self._initialized:
            return

        # --- ChromaDB ---
        try:
            import chromadb
            persist_dir = settings.chroma_persist_dir
            os.makedirs(persist_dir, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name="rag_chunks",
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB initialized at {persist_dir}, {self._collection.count()} chunks")
        except Exception as e:
            logger.error(f"ChromaDB initialization failed: {e}")
            self._collection = None

        # --- Load persisted BM25 ---
        self._load_bm25()
        self._initialized = True

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: Optional[List[List[float]]] = None,
    ) -> int:
        """Add chunks to both indexes.

        Args:
            chunks: List of chunks to add
            embeddings: Pre-computed embeddings (optional, will be stored in Chroma)

        Returns:
            Number of chunks added
        """
        self._ensure_initialized()

        if not chunks:
            return 0

        # --- Add to ChromaDB ---
        if self._collection is not None:
            ids = [c.id for c in chunks]
            documents = [c.text for c in chunks]
            metadatas = [
                {
                    "source_doc_id": c.metadata.source_doc_id,
                    "source_doc_name": c.metadata.source_doc_name,
                    "section_title": c.metadata.section_title or "",
                    "page_number": c.metadata.page_number or 0,
                    "parent_chunk_id": c.metadata.parent_chunk_id or "",
                    "doc_type": c.metadata.doc_type,
                    "is_table": c.metadata.is_table,
                    "chunk_index": c.metadata.chunk_index,
                }
                for c in chunks
            ]

            try:
                if embeddings:
                    self._collection.upsert(
                        ids=ids,
                        documents=documents,
                        metadatas=metadatas,
                        embeddings=embeddings,
                    )
                else:
                    self._collection.upsert(
                        ids=ids,
                        documents=documents,
                        metadatas=metadatas,
                    )
                logger.info(f"Added {len(chunks)} chunks to ChromaDB")
            except Exception as e:
                logger.error(f"ChromaDB upsert failed: {e}")

        # --- Add to BM25 ---
        for chunk in chunks:
            tokens = _tokenize(chunk.text)
            self._bm25_corpus.append({
                "chunk_id": chunk.id,
                "tokens": tokens,
                "text": chunk.text,
                "metadata": chunk.metadata.model_dump(),
            })

        self._rebuild_bm25()
        self._persist_bm25()

        return len(chunks)

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document from both indexes."""
        self._ensure_initialized()
        removed = 0

        # --- Remove from ChromaDB ---
        if self._collection is not None:
            try:
                results = self._collection.get(
                    where={"source_doc_id": doc_id},
                )
                if results["ids"]:
                    self._collection.delete(ids=results["ids"])
                    removed = len(results["ids"])
                    logger.info(f"Removed {removed} chunks from ChromaDB for doc {doc_id}")
            except Exception as e:
                logger.error(f"ChromaDB delete failed: {e}")

        # --- Remove from BM25 ---
        before_count = len(self._bm25_corpus)
        self._bm25_corpus = [
            entry for entry in self._bm25_corpus
            if entry["metadata"].get("source_doc_id") != doc_id
        ]
        bm25_removed = before_count - len(self._bm25_corpus)
        if bm25_removed > 0:
            self._rebuild_bm25()
            self._persist_bm25()
            logger.info(f"Removed {bm25_removed} chunks from BM25 for doc {doc_id}")

        return max(removed, bm25_removed)

    def search_dense(
        self,
        query_embedding: List[float],
        top_k: int = 30,
    ) -> List[Tuple[str, float, str, Dict]]:
        """Dense vector search via ChromaDB.

        Returns: [(chunk_id, score, text, metadata), ...]
        """
        self._ensure_initialized()

        if self._collection is None or self._collection.count() == 0:
            return []

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._collection.count()),
                include=["documents", "metadatas", "distances"],
            )

            hits = []
            for i in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][i]
                # ChromaDB returns distance, convert to similarity
                distance = results["distances"][0][i]
                score = 1.0 - distance  # cosine distance -> similarity
                text = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                hits.append((chunk_id, score, text, metadata))

            return hits

        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            return []

    def search_sparse(
        self,
        query: str,
        top_k: int = 30,
    ) -> List[Tuple[str, float, str, Dict]]:
        """Sparse BM25 search.

        Returns: [(chunk_id, score, text, metadata), ...]
        """
        self._ensure_initialized()

        if self._bm25 is None or not self._bm25_corpus:
            return []

        try:
            tokens = _tokenize(query)
            scores = self._bm25.get_scores(tokens)

            # Get top-k indices
            top_indices = scores.argsort()[::-1][:top_k]

            hits = []
            for idx in top_indices:
                if scores[idx] <= 0:
                    continue
                entry = self._bm25_corpus[idx]
                hits.append((
                    entry["chunk_id"],
                    float(scores[idx]),
                    entry["text"],
                    entry["metadata"],
                ))

            return hits

        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return []

    def get_chunk_count(self) -> int:
        """Get total number of indexed chunks."""
        self._ensure_initialized()
        if self._collection is not None:
            return self._collection.count()
        return len(self._bm25_corpus)

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict]:
        """Get specific chunks by ID from ChromaDB."""
        self._ensure_initialized()
        if self._collection is None:
            return []
        try:
            results = self._collection.get(ids=chunk_ids, include=["documents", "metadatas"])
            chunks = []
            for i in range(len(results["ids"])):
                chunks.append({
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                })
            return chunks
        except Exception:
            return []

    def _rebuild_bm25(self):
        """Rebuild BM25 index from corpus."""
        from rank_bm25 import BM25Okapi

        if not self._bm25_corpus:
            self._bm25 = None
            return

        tokenized_corpus = [entry["tokens"] for entry in self._bm25_corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def _persist_bm25(self):
        """Save BM25 corpus to disk."""
        persist_dir = settings.bm25_persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        path = os.path.join(persist_dir, "bm25_corpus.pkl")

        try:
            with open(path, "wb") as f:
                pickle.dump(self._bm25_corpus, f)
        except Exception as e:
            logger.error(f"BM25 persistence failed: {e}")

    def _load_bm25(self):
        """Load BM25 corpus from disk."""
        path = os.path.join(settings.bm25_persist_dir, "bm25_corpus.pkl")

        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    self._bm25_corpus = pickle.load(f)
                self._rebuild_bm25()
                logger.info(f"Loaded BM25 index with {len(self._bm25_corpus)} chunks")
            except Exception as e:
                logger.error(f"BM25 load failed: {e}")
                self._bm25_corpus = []


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    import re
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


# Global index instance
hybrid_index = HybridIndex()
