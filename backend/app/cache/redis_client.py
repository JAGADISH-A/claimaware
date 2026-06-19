"""Redis cache service."""

import json
from typing import Any

import redis.asyncio as redis

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings


class RedisCacheService(ICacheService):
    """Redis-backed cache implementation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: redis.Redis | None = None

    async def connect(self) -> None:
        """Establish Redis connection."""
        self._client = redis.from_url(
            str(self._settings.redis_url),
            encoding="utf-8",
            decode_responses=True,
        )

    async def disconnect(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get(self, key: str) -> Any | None:
        if self._client is None:
            return None
        value = await self._client.get(key)
        if value is None:
            return None
        return json.loads(value)

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> bool:
        if self._client is None:
            return False
        payload = json.dumps(value, default=str)
        ttl = ttl_seconds if ttl_seconds is not None else self._settings.redis_ttl_seconds
        await self._client.set(key, payload, ex=ttl)
        return True

    async def delete(self, key: str) -> bool:
        if self._client is None:
            return False
        deleted = await self._client.delete(key)
        return deleted > 0

    async def exists(self, key: str) -> bool:
        if self._client is None:
            return False
        return bool(await self._client.exists(key))

    async def ping(self) -> bool:
        if self._client is None:
            return False
        return await self._client.ping()
