"""Key/value caches with TTL: Redis when REDIS_URL is set, in-process LRU otherwise.

Used for LLM response caching (temperature 0 only), retrieval caching and
short-term memory. Values must be JSON-serialisable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from app.config import settings

logger = logging.getLogger(__name__)


def make_key(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class TTLCache:
    def __init__(self, namespace: str, max_items: int = 2000, default_ttl: float = 600):
        self.ns = namespace
        self.max_items = max_items
        self.default_ttl = default_ttl
        self._data: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._data.get(key)
            if item is None or item[0] < time.monotonic():
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            self._data[key] = (time.monotonic() + (ttl or self.default_ttl), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            doomed = [k for k in self._data if k.startswith(prefix)]
            for k in doomed:
                del self._data[k]
            return len(doomed)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict:
        return {"backend": "memory", "items": len(self._data), "hits": self.hits, "misses": self.misses}


class RedisCache(TTLCache):
    def __init__(self, namespace: str, client, default_ttl: float = 600):
        super().__init__(namespace, default_ttl=default_ttl)
        self._r = client

    def _k(self, key: str) -> str:
        return f"rag:{self.ns}:{key}"

    def get(self, key):
        try:
            raw = self._r.get(self._k(key))
        except Exception as e:  # noqa: BLE001 — degrade to miss on Redis outage
            logger.warning(f"redis get failed: {e}")
            return None
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(raw)

    def set(self, key, value, ttl=None):
        try:
            self._r.set(self._k(key), json.dumps(value, default=str), ex=int(ttl or self.default_ttl))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"redis set failed: {e}")

    def delete(self, key):
        try:
            self._r.delete(self._k(key))
        except Exception:  # noqa: BLE001
            pass

    def delete_prefix(self, prefix):
        n = 0
        try:
            for k in self._r.scan_iter(self._k(prefix) + "*"):
                self._r.delete(k)
                n += 1
        except Exception:  # noqa: BLE001
            pass
        return n

    def clear(self):
        self.delete_prefix("")

    def stats(self):
        return {"backend": "redis", "hits": self.hits, "misses": self.misses}


_redis_client = None


def get_cache(namespace: str, default_ttl: float = 600) -> TTLCache:
    global _redis_client
    if settings.redis_url:
        try:
            if _redis_client is None:
                import redis
                _redis_client = redis.Redis.from_url(settings.redis_url, socket_timeout=1.0)
                _redis_client.ping()
            return RedisCache(namespace, _redis_client, default_ttl)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Redis unavailable ({e}); using in-process cache for '{namespace}'")
    return TTLCache(namespace, default_ttl=default_ttl)


llm_cache = get_cache("llm", default_ttl=3600)
retrieval_cache = get_cache("retrieval", default_ttl=300)
