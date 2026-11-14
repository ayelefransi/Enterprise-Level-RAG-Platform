"""Embedding module — dual-mode: HuggingFace Inference API or local sentence-transformers.

Supports batch embedding with progress callbacks for the UI.
"""

import logging
import os
from typing import List, Optional, Callable

import httpx
import numpy as np

from app.config import settings, pipeline_config

logger = logging.getLogger(__name__)

# Cache for local model
_local_model = None


class Embedder:
    """Unified embedder supporting API and local modes."""

    def __init__(self, mode: Optional[str] = None, model_name: Optional[str] = None):
        self.mode = mode or settings.embedding_mode
        self.model_name = model_name or pipeline_config.embedding_model
        self._dimension: Optional[int] = None

    @property
    def dimension(self) -> int:
        """Get embedding dimension (lazy)."""
        if self._dimension is None:
            # Embed a test string to get dimension
            test = self.embed_texts(["test"])
            if test:
                self._dimension = len(test[0])
            else:
                self._dimension = 1024  # Default for bge-large
        return self._dimension

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[List[float]]:
        """Embed a list of texts.

        Args:
            texts: List of strings to embed
            batch_size: Number of texts per batch
            progress_callback: Optional (current, total) callback

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        if self.mode == "hashing":
            return [hashing_embed(t) for t in texts]
        if self.mode == "local":
            return self._embed_local(texts, batch_size, progress_callback)
        else:
            return self._embed_api(texts, batch_size, progress_callback)

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query (may use different prefix for asymmetric models)."""
        # BGE models use "Represent this sentence for searching relevant passages: " prefix for queries
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"
        result = self.embed_texts([query])
        return result[0] if result else []

    def _embed_api(
        self,
        texts: List[str],
        batch_size: int,
        progress_callback: Optional[Callable],
    ) -> List[List[float]]:
        """Embed via HuggingFace Inference API (free tier)."""
        api_key = settings.huggingface_api_key
        if not api_key:
            logger.warning("No HuggingFace API key, falling back to local embedding")
            return self._embed_local(texts, batch_size, progress_callback)

        url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{self.model_name}"
        headers = {"Authorization": f"Bearer {api_key}"}

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = httpx.post(
                    url,
                    json={"inputs": batch, "options": {"wait_for_model": True}},
                    headers=headers,
                    timeout=60.0,
                )
                response.raise_for_status()
                batch_embeddings = response.json()

                # Handle nested response format
                for emb in batch_embeddings:
                    if isinstance(emb[0], list):
                        # Mean pooling for token-level embeddings
                        emb = np.mean(emb, axis=0).tolist()
                    all_embeddings.append(emb)

                if progress_callback:
                    progress_callback(min(i + batch_size, len(texts)), len(texts))

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    logger.warning("HuggingFace API rate limited, falling back to local")
                    return self._embed_local(texts, batch_size, progress_callback)
                raise
            except Exception as e:
                logger.error(f"HuggingFace API error: {e}")
                return self._embed_local(texts, batch_size, progress_callback)

        return all_embeddings

    def _embed_local(
        self,
        texts: List[str],
        batch_size: int,
        progress_callback: Optional[Callable],
    ) -> List[List[float]]:
        """Embed locally using sentence-transformers."""
        global _local_model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            # Zero vectors would silently poison the dense index (cosine is undefined).
            # Return nothing so callers index without embeddings / skip dense search.
            logger.error("sentence-transformers not installed, cannot embed locally")
            return []

        if _local_model is None:
            logger.info(f"Loading local embedding model: {self.model_name}")
            _local_model = SentenceTransformer(self.model_name)

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_emb = _local_model.encode(batch, show_progress_bar=False)
            all_embeddings.extend(batch_emb.tolist())

            if progress_callback:
                progress_callback(min(i + batch_size, len(texts)), len(texts))

        return all_embeddings


HASHING_DIM = 384


def hashing_embed(text: str, dim: int = HASHING_DIM) -> List[float]:
    """Deterministic offline embedding (signed feature hashing of unigrams + bigrams).

    Not semantic — it captures lexical overlap only. Used for tests and for
    fully offline deployments (EMBEDDING_MODE=hashing); reported as such.
    """
    import hashlib
    import re
    tokens = re.findall(r"\w+", text.lower())
    feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    vec = np.zeros(dim, dtype=np.float32)
    for f in feats:
        h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    norm = float(np.linalg.norm(vec))
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


# Global embedder instance
embedder = Embedder()
