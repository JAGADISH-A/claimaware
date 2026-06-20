"""Metrics endpoint for monitoring Gemini API performance."""

from fastapi import APIRouter

from app.core.metrics import get_metrics_collector

router = APIRouter()


@router.get("/metrics")
async def get_metrics() -> dict[str, object]:
    """Return collected metrics for Gemini API calls and system performance.

    Includes per-provider metrics (vision, manipulation, claim_understanding)
    and aggregate system metrics. Tracks API calls, latency, retries,
    failures, cache hits/misses, and rate limiter waits.
    """
    collector = get_metrics_collector()
    return collector.get_metrics()
