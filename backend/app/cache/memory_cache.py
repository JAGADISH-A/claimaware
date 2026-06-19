"""In-memory cache for tests and local development."""

from typing import Any

from app.cache.interfaces.cache_service import ICacheService


class InMemoryCacheService(ICacheService):
    """Simple in-memory cache implementing ICacheService."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    async def get(self, key: str) -> Any | None:
        return self._store.get(key)

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> bool:
        _ = ttl_seconds
        self._store[key] = value
        return True

    async def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    async def exists(self, key: str) -> bool:
        return key in self._store

    async def ping(self) -> bool:
        return True

    def clear(self) -> None:
        self._store.clear()
