"""Async token bucket rate limiter for Gemini API calls.

Provides a shared, async-safe rate limiter that can be used across
all providers to prevent exceeding API rate limits. Uses a token
bucket algorithm with configurable burst and sustained rates.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from app.logging import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)


class AsyncTokenBucketRateLimiter:
    """Async token bucket rate limiter.

    Tokens are added at a steady rate up to the burst limit.
    Each API call consumes one token. If no tokens are available,
    the caller waits until tokens are replenished.
    """

    def __init__(
        self,
        burst: int = 10,
        sustained_per_second: float = 2.0,
    ) -> None:
        """Initialize the rate limiter.

        Parameters
        ----------
        burst:
            Maximum number of tokens (allows burst requests).
        sustained_per_second:
            Rate at which tokens are replenished per second.
        """
        self._burst = burst
        self._sustained = sustained_per_second
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Acquire a token, waiting if necessary."""
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    logger.debug(
                        "Rate limiter: acquired token (%.1f remaining)",
                        self._tokens,
                    )
                    return

            # Wait before retrying
            wait_time = 1.0 / self._sustained
            logger.debug("Rate limiter: waiting %.2fs for token", wait_time)
            await asyncio.sleep(wait_time)

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(
            self._burst,
            self._tokens + elapsed * self._sustained,
        )
        self._last_refill = now

    @property
    def available_tokens(self) -> float:
        """Current number of available tokens (approximate)."""
        self._refill()
        return self._tokens

    @property
    def burst(self) -> int:
        return self._burst

    @property
    def sustained_per_second(self) -> float:
        return self._sustained


class AsyncConcurrencyLimiter:
    """Async semaphore-based concurrency limiter.

    Limits the number of concurrent in-flight Gemini API calls
    across all providers. This prevents resource exhaustion when
    processing many claims simultaneously.
    """

    def __init__(self, max_concurrent: int = 5) -> None:
        """Initialize the concurrency limiter.

        Parameters
        ----------
        max_concurrent:
            Maximum number of concurrent API calls allowed.
        """
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_concurrent = max_concurrent

    async def acquire(self) -> None:
        """Acquire a concurrency slot, waiting if necessary."""
        await self._semaphore.acquire()
        logger.debug(
            "Concurrency limiter: acquired slot (max=%d)",
            self._max_concurrent,
        )

    def release(self) -> None:
        """Release a concurrency slot."""
        self._semaphore.release()
        logger.debug("Concurrency limiter: released slot")

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def locked(self) -> bool:
        """True if all slots are currently in use."""
        return self._semaphore.locked()
