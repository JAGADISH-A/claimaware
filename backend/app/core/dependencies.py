"""Dependency injection container and FastAPI dependencies."""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request

from app.cache.interfaces.cache_service import ICacheService
from app.cache.redis_client import RedisCacheService
from app.config.settings import Settings, get_settings
from app.core.metrics import MetricsCollector, get_metrics_collector
from app.core.rate_limiter import AsyncConcurrencyLimiter, AsyncTokenBucketRateLimiter
from app.engines.claim_understanding_engine import LLMClaimUnderstandingEngine
from app.engines.evidence_requirement_engine import EvidenceRequirementEngine
from app.engines.image_integrity_engine import ImageIntegrityEngine
from app.engines.user_history_engine import UserHistoryEngine
from app.engines.vision_analysis_engine import VisionAnalysisEngine
from app.engines.vision.providers import IVisionProvider
from app.evaluation.claim_evaluator import ClaimEvaluator
from app.evaluation.decision_engine import DecisionEngine
from app.orchestrator.claim_processing_orchestrator import ClaimProcessingOrchestrator
from app.orchestrator.interfaces.claim_processing_orchestrator import IClaimProcessingOrchestrator
from app.orchestrator.interfaces.verification_orchestrator import IVerificationOrchestrator
from app.orchestrator.output_aggregator import OutputAggregator
from app.orchestrator.pipeline_state_manager import RedisPipelineStateManager
from app.services.dataset_loader_service import DatasetLoaderService
from app.services.interfaces.dataset_loader_service import IDatasetLoaderService
from app.services.interfaces.claim_service import IClaimService
from app.services.claim_service import ClaimService
from app.repositories.claim_repository import InMemoryClaimRepository
from app.repositories.interfaces.claim_repository import IClaimRepository
from app.services.interfaces.verification_service import IVerificationService
from app.services.verification_service import VerificationService


def get_claim_repository() -> IClaimRepository:
    """Provide claim repository instance."""
    return InMemoryClaimRepository()


# Shared rate limiter for all Gemini API calls
_rate_limiter_instance: AsyncTokenBucketRateLimiter | None = None


def get_rate_limiter() -> AsyncTokenBucketRateLimiter:
    """Provide a shared rate limiter instance for Gemini API calls."""
    global _rate_limiter_instance
    if _rate_limiter_instance is None:
        settings = get_settings()
        _rate_limiter_instance = AsyncTokenBucketRateLimiter(
            burst=settings.rate_limit_burst,
            sustained_per_second=settings.rate_limit_sustained_per_second,
        )
    return _rate_limiter_instance


# Shared concurrency limiter for all Gemini API calls
_concurrency_limiter_instance: AsyncConcurrencyLimiter | None = None


def get_concurrency_limiter() -> AsyncConcurrencyLimiter:
    """Provide a shared concurrency limiter instance for Gemini API calls."""
    global _concurrency_limiter_instance
    if _concurrency_limiter_instance is None:
        settings = get_settings()
        _concurrency_limiter_instance = AsyncConcurrencyLimiter(
            max_concurrent=settings.max_concurrent_llm_calls,
        )
    return _concurrency_limiter_instance


def get_cache_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RedisCacheService:
    """Provide Redis cache service instance."""
    return RedisCacheService(settings)


async def get_cache_service_connected(
    cache: Annotated[RedisCacheService, Depends(get_cache_service)],
) -> AsyncGenerator[ICacheService, None]:
    """Provide connected cache service with lifecycle management."""
    await cache.connect()
    try:
        yield cache
    finally:
        await cache.disconnect()


def get_claim_service(
    repository: Annotated[IClaimRepository, Depends(get_claim_repository)],
) -> IClaimService:
    """Provide claim service instance."""
    return ClaimService(claim_repository=repository)


def get_vision_provider(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: ICacheService | None = None,
    rate_limiter: AsyncTokenBucketRateLimiter | None = None,
    concurrency_limiter: AsyncConcurrencyLimiter | None = None,
    metrics: MetricsCollector | None = None,
) -> IVisionProvider:
    """Provide vision-language model provider instance."""
    from app.engines.vision.providers import GeminiVisionProvider, StubVisionProvider

    if settings.gemini_api_key:
        return GeminiVisionProvider(
            settings=settings,
            cache=cache,
            rate_limiter=rate_limiter,
            concurrency_limiter=concurrency_limiter,
            metrics=metrics,
        )
    return StubVisionProvider(settings=settings)


def get_dataset_loader_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> IDatasetLoaderService:
    """Provide dataset loader service instance."""
    return DatasetLoaderService(settings=settings)


def get_claim_understanding_engine(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> LLMClaimUnderstandingEngine:
    """Provide claim understanding engine instance."""
    rate_limiter = get_rate_limiter()
    concurrency_limiter = get_concurrency_limiter()
    return LLMClaimUnderstandingEngine(
        settings=settings,
        cache=cache,
        rate_limiter=rate_limiter,
        concurrency_limiter=concurrency_limiter,
    )


def get_vision_analysis_engine(
    provider: Annotated[IVisionProvider, Depends(get_vision_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> VisionAnalysisEngine:
    """Provide vision analysis engine instance."""
    return VisionAnalysisEngine(provider=provider, settings=settings)


def get_image_integrity_engine(
    provider: Annotated[IVisionProvider, Depends(get_vision_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> ImageIntegrityEngine:
    """Provide image integrity engine instance."""
    from app.engines.integrity.providers import GeminiManipulationProvider, StubManipulationProvider

    rate_limiter = get_rate_limiter()
    concurrency_limiter = get_concurrency_limiter()
    metrics = get_metrics_collector()
    manipulation = (
        GeminiManipulationProvider(
            settings=settings,
            rate_limiter=rate_limiter,
            concurrency_limiter=concurrency_limiter,
            metrics=metrics,
        )
        if settings.gemini_api_key
        else StubManipulationProvider()
    )

    return ImageIntegrityEngine(
        vision_provider=provider,
        settings=settings,
        manipulation_provider=manipulation,
        cache=cache,
    )


def get_evidence_requirement_engine(
    dataset_loader: Annotated[IDatasetLoaderService, Depends(get_dataset_loader_service)],
) -> EvidenceRequirementEngine:
    """Provide evidence requirement engine instance."""
    return EvidenceRequirementEngine(dataset_loader=dataset_loader)


def get_user_history_engine(
    dataset_loader: Annotated[IDatasetLoaderService, Depends(get_dataset_loader_service)],
) -> UserHistoryEngine:
    """Provide user history engine instance."""
    return UserHistoryEngine(dataset_loader=dataset_loader)


def get_decision_engine() -> DecisionEngine:
    """Provide the deterministic decision engine instance."""
    return DecisionEngine()


def get_claim_processing_orchestrator(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> IClaimProcessingOrchestrator:
    """Provide claim processing orchestrator with all production pipeline dependencies."""
    state_manager = RedisPipelineStateManager(cache=cache, settings=settings)
    rate_limiter = get_rate_limiter()
    concurrency_limiter = get_concurrency_limiter()
    metrics = get_metrics_collector()
    provider = get_vision_provider(
        settings,
        cache=cache,
        rate_limiter=rate_limiter,
        concurrency_limiter=concurrency_limiter,
        metrics=metrics,
    )
    dataset_loader = get_dataset_loader_service(settings)

    return ClaimProcessingOrchestrator(
        claim_understanding_engine=get_claim_understanding_engine(settings, cache),
        vision_analysis_engine=get_vision_analysis_engine(provider, settings, cache),
        image_integrity_engine=get_image_integrity_engine(provider, settings, cache),
        evidence_requirement_engine=get_evidence_requirement_engine(dataset_loader),
        user_history_engine=get_user_history_engine(dataset_loader),
        decision_engine=DecisionEngine(),
        cache=cache,
        state_manager=state_manager,
        output_aggregator=OutputAggregator(),
        settings=settings,
    )


def get_verification_orchestrator(
    orchestrator: Annotated[
        IClaimProcessingOrchestrator, Depends(get_claim_processing_orchestrator)
    ],
) -> IVerificationOrchestrator:
    """Provide backward-compatible verification orchestrator."""
    return orchestrator  # type: ignore[return-value]


def get_verification_service(
    orchestrator: Annotated[IVerificationOrchestrator, Depends(get_verification_orchestrator)],
) -> IVerificationService:
    """Provide verification service instance."""
    return VerificationService(orchestrator=orchestrator)


def get_claim_evaluator() -> ClaimEvaluator:
    """Provide the claim evaluator instance."""
    return ClaimEvaluator()


def get_app_settings(request: Request) -> Settings:
    """Retrieve settings from application state."""
    return request.app.state.settings
