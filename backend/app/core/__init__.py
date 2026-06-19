"""Core application utilities."""

from app.core.dependencies import (
    get_app_settings,
    get_cache_service,
    get_cache_service_connected,
    get_claim_repository,
    get_claim_service,
    get_dataset_loader_service,
    get_verification_orchestrator,
    get_verification_service,
)

__all__ = [
    "get_app_settings",
    "get_cache_service",
    "get_cache_service_connected",
    "get_claim_repository",
    "get_claim_service",
    "get_dataset_loader_service",
    "get_verification_orchestrator",
    "get_verification_service",
]
