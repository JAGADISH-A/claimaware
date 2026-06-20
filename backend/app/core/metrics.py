"""Metrics collector for Gemini API calls and system performance.

Provides a thread-safe, in-memory metrics collector that tracks
API calls, latency, retries, failures, and cache performance.
Exposes metrics via a JSON endpoint.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from app.logging import get_logger

logger = get_logger(__name__)


@dataclass
class APIMetrics:
    """Metrics for a specific API endpoint/provider."""

    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retried_calls: int = 0
    total_latency_ms: float = 0.0
    min_latency_ms: float = float("inf")
    max_latency_ms: float = 0.0

    # Cache metrics
    cache_hits: int = 0
    cache_misses: int = 0

    # Rate limiter metrics
    rate_limited_waits: int = 0
    total_wait_time_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return round(self.total_latency_ms / self.total_calls, 2)

    @property
    def success_rate(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return round(self.successful_calls / self.total_calls, 4)

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return round(self.cache_hits / total, 4)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_calls": self.total_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "retried_calls": self.retried_calls,
            "avg_latency_ms": self.avg_latency_ms,
            "min_latency_ms": (
                round(self.min_latency_ms, 2)
                if self.min_latency_ms != float("inf")
                else 0
            ),
            "max_latency_ms": round(self.max_latency_ms, 2),
            "success_rate": self.success_rate,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate,
            "rate_limited_waits": self.rate_limited_waits,
            "total_wait_time_ms": round(self.total_wait_time_ms, 2),
        }


class MetricsCollector:
    """Thread-safe in-memory metrics collector.

    Tracks metrics per provider (vision, manipulation, claim_understanding)
    and provides aggregate system metrics.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._providers: dict[str, APIMetrics] = {}
        self._system: APIMetrics = APIMetrics()

    def _get_or_create(self, provider: str) -> APIMetrics:
        if provider not in self._providers:
            self._providers[provider] = APIMetrics()
        return self._providers[provider]

    def record_api_call(
        self,
        provider: str,
        latency_ms: float,
        success: bool,
        retried: bool = False,
    ) -> None:
        """Record a single API call."""
        with self._lock:
            metrics = self._get_or_create(provider)
            metrics.total_calls += 1
            metrics.total_latency_ms += latency_ms
            metrics.min_latency_ms = min(metrics.min_latency_ms, latency_ms)
            metrics.max_latency_ms = max(metrics.max_latency_ms, latency_ms)

            if success:
                metrics.successful_calls += 1
            else:
                metrics.failed_calls += 1

            if retried:
                metrics.retried_calls += 1

            # Also update system totals
            self._system.total_calls += 1
            self._system.total_latency_ms += latency_ms
            self._system.min_latency_ms = min(
                self._system.min_latency_ms, latency_ms
            )
            self._system.max_latency_ms = max(
                self._system.max_latency_ms, latency_ms
            )
            if success:
                self._system.successful_calls += 1
            else:
                self._system.failed_calls += 1
            if retried:
                self._system.retried_calls += 1

    def record_cache_hit(self, provider: str) -> None:
        """Record a cache hit."""
        with self._lock:
            metrics = self._get_or_create(provider)
            metrics.cache_hits += 1
            self._system.cache_hits += 1

    def record_cache_miss(self, provider: str) -> None:
        """Record a cache miss."""
        with self._lock:
            metrics = self._get_or_create(provider)
            metrics.cache_misses += 1
            self._system.cache_misses += 1

    def record_rate_limit_wait(self, provider: str, wait_ms: float) -> None:
        """Record a rate limiter wait."""
        with self._lock:
            metrics = self._get_or_create(provider)
            metrics.rate_limited_waits += 1
            metrics.total_wait_time_ms += wait_ms
            self._system.rate_limited_waits += 1
            self._system.total_wait_time_ms += wait_ms

    def get_metrics(self) -> dict[str, object]:
        """Get all metrics as a dictionary."""
        uptime_seconds = round(time.monotonic() - self._start_time, 2)
        with self._lock:
            return {
                "uptime_seconds": uptime_seconds,
                "system": self._system.to_dict(),
                "providers": {
                    name: m.to_dict() for name, m in self._providers.items()
                },
            }

    def reset(self) -> None:
        """Reset all metrics (useful for testing)."""
        with self._lock:
            self._providers.clear()
            self._system = APIMetrics()
            self._start_time = time.monotonic()


# Global singleton instance
_metrics_collector: MetricsCollector | None = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create the global metrics collector instance."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector
