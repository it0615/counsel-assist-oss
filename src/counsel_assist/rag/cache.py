from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any


class RetrievalCacheUnavailable(RuntimeError):
    pass


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()


class RetrievalCache(ABC):
    @abstractmethod
    async def get_json(self, namespace: str, key: str) -> Any | None: ...

    @abstractmethod
    async def set_json(self, namespace: str, key: str, value: Any, ttl_seconds: int) -> None: ...

    @abstractmethod
    async def invalidate_version(self, tenant_id: str, version: str) -> int: ...


class InMemoryRetrievalCache(RetrievalCache):
    def __init__(self) -> None:
        self._values: dict[str, Any] = {}

    async def get_json(self, namespace: str, key: str) -> Any | None:
        return self._values.get(f"{namespace}:{key}")

    async def set_json(self, namespace: str, key: str, value: Any, ttl_seconds: int) -> None:
        self._values[f"{namespace}:{key}"] = value

    async def invalidate_version(self, tenant_id: str, version: str) -> int:
        prefix = f"retrieval:{tenant_id}:{version}:"
        keys = [key for key in self._values if key.startswith(prefix)]
        for key in keys:
            del self._values[key]
        return len(keys)


class RedisRetrievalCache(RetrievalCache):
    def __init__(self, url: str, prefix: str = "counsel") -> None:
        try:
            from redis.asyncio import Redis
        except ImportError as exc:
            raise RuntimeError("install the 'redis' extra to use RedisRetrievalCache") from exc
        self.client = Redis.from_url(url, decode_responses=True)
        self.prefix = prefix

    def _key(self, namespace: str, key: str) -> str:
        return f"{self.prefix}:{namespace}:{key}"

    async def get_json(self, namespace: str, key: str) -> Any | None:
        try:
            value = await self.client.get(self._key(namespace, key))
        except Exception:
            raise RetrievalCacheUnavailable("retrieval cache is unavailable") from None
        return json.loads(value) if value is not None else None

    async def set_json(self, namespace: str, key: str, value: Any, ttl_seconds: int) -> None:
        try:
            await self.client.set(self._key(namespace, key), json.dumps(value, ensure_ascii=False), ex=ttl_seconds)
        except Exception:
            raise RetrievalCacheUnavailable("retrieval cache is unavailable") from None

    async def invalidate_version(self, tenant_id: str, version: str) -> int:
        pattern = self._key("retrieval", f"{tenant_id}:{version}:*")
        try:
            keys = [key async for key in self.client.scan_iter(pattern)]
            return int(await self.client.delete(*keys)) if keys else 0
        except Exception:
            raise RetrievalCacheUnavailable("retrieval cache is unavailable") from None

    async def close(self) -> None:
        await self.client.aclose()
