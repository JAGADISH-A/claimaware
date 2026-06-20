"""Health check endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings, get_settings
from app.core.dependencies import get_cache_service_connected

router = APIRouter()


@router.get("/health")
async def health_check(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    """Basic liveness probe."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "llm_model": settings.llm_model,
        "llm_provider": settings.llm_provider,
    }


@router.get("/health/ready")
async def readiness_check(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> dict[str, str | bool]:
    """Readiness probe including dependency checks."""
    cache_ok = await cache.ping()
    return {
        "status": "ready" if cache_ok else "degraded",
        "service": settings.app_name,
        "redis": cache_ok,
        "llm_model": settings.llm_model,
        "llm_provider": settings.llm_provider,
        "gemini_configured": bool(settings.gemini_api_key),
    }
