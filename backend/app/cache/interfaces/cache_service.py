"""Cache service interface."""

from abc import ABC, abstractmethod
from typing import Any


class ICacheService(ABC):
    """Contract for key-value caching operations."""

    @abstractmethod
    async def get(self, key: str) -> Any | None:
        """Retrieve a cached value by key."""
        ...

    @abstractmethod
    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> bool:
        """Store a value with optional TTL."""
        ...

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Remove a cached value."""
        ...

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if a key exists in cache."""
        ...

    @abstractmethod
    async def ping(self) -> bool:
        """Health check for cache connectivity."""
        ...
