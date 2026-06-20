"""Gemini response cache for provider-level caching.

Caches raw Gemini API responses using a deterministic key derived from
model, prompt text, and image content hashes. This prevents redundant
API calls for identical inputs and reduces latency for repeated queries.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.cache.interfaces.cache_service import ICacheService
from app.logging import get_logger

logger = get_logger(__name__)

_CACHE_PREFIX = "gemini_response"
_DEFAULT_TTL_SECONDS = 3600


class GeminiResponseCache:
    """Provider-level response cache for Gemini API calls.

    Generates deterministic cache keys from request parameters and stores
    responses in the provided ICacheService backend.
    """

    def __init__(
        self,
        cache_service: ICacheService | None = None,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        self._cache = cache_service
        self._ttl = ttl_seconds

    @property
    def enabled(self) -> bool:
        return self._cache is not None

    def build_key(
        self,
        model: str,
        prompt_text: str,
        image_hashes: list[str] | None = None,
        config_version: str = "1",
    ) -> str:
        """Generate a deterministic cache key from request parameters."""
        components = [model, config_version, prompt_text]
        if image_hashes:
            components.extend(sorted(image_hashes))

        content = "|".join(components)
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:24]
        return f"{_CACHE_PREFIX}:{content_hash}"

    @staticmethod
    def hash_image(data: bytes) -> str:
        """Generate a stable hash for image content."""
        return hashlib.sha256(data).hexdigest()[:16]

    async def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve a cached response by key."""
        if not self.enabled:
            return None
        try:
            cached = await self._cache.get(key)  # type: ignore[union-attr]
            if cached is not None:
                logger.debug("Cache hit for key: %s", key)
                return cached
            logger.debug("Cache miss for key: %s", key)
            return None
        except Exception as exc:
            logger.debug("Cache read failed: %s", exc)
            return None

    async def set(
        self,
        key: str,
        text: str,
        model: str,
        usage: dict[str, int] | None = None,
    ) -> None:
        """Store a response in the cache."""
        if not self.enabled:
            return
        try:
            payload = {
                "text": text,
                "model": model,
                "usage": usage,
            }
            await self._cache.set(key, payload, ttl_seconds=self._ttl)  # type: ignore[union-attr]
            logger.debug("Cache stored for key: %s", key)
        except Exception as exc:
            logger.debug("Cache write failed: %s", exc)

    async def invalidate(self, key: str) -> bool:
        """Remove a cached response."""
        if not self.enabled:
            return False
        try:
            return await self._cache.delete(key)  # type: ignore[union-attr]
        except Exception as exc:
            logger.debug("Cache delete failed: %s", exc)
            return False
