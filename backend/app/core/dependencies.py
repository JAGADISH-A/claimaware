"""Dependency injection container and FastAPI dependencies."""

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request

from app.cache.interfaces.cache_service import ICacheService
from app.cache.redis_client import RedisCacheService
from app.config.settings import Settings, get_settings
from app.engines.claim_understanding_engine import LLMClaimUnderstandingEngine
from app.engines.damage_detection_engine import OpenCVDamageDetectionEngine
from app.engines.evidence_requirement_engine import EvidenceRequirementEngine
from app.engines.image_analysis_engine import OpenCVImageAnalysisEngine
from app.engines.image_integrity_engine import ImageIntegrityEngine
from app.engines.interfaces.claim_understanding import IClaimUnderstandingEngine
from app.engines.interfaces.evidence_requirement import IEvidenceRequirementEngine
from app.engines.interfaces.image_integrity import IImageIntegrityEngine
from app.engines.interfaces.user_history import IUserHistoryEngine
from app.engines.interfaces.vision_analysis import IVisionAnalysisEngine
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
from app.repositories.claim_repository import InMemoryClaimRepository
from app.repositories.interfaces.claim_repository import IClaimRepository
from app.services.claim_service import ClaimService
from app.services.dataset_loader_service import DatasetLoaderService
from app.services.interfaces.claim_service import IClaimService
from app.services.interfaces.dataset_loader_service import IDatasetLoaderService
from app.services.interfaces.verification_service import IVerificationService
from app.services.verification_service import VerificationService


def get_claim_repository() -> IClaimRepository:
    """Provide claim repository instance."""
    return InMemoryClaimRepository()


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


def get_claim_processing_orchestrator(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> IClaimProcessingOrchestrator:
    """Provide claim processing orchestrator with all pipeline dependencies."""
    state_manager = RedisPipelineStateManager(cache=cache, settings=settings)
    return ClaimProcessingOrchestrator(
        image_engine=OpenCVImageAnalysisEngine(),
        damage_engine=OpenCVDamageDetectionEngine(),
        evaluator=ClaimEvaluator(),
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


def get_dataset_loader_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> IDatasetLoaderService:
    """Provide dataset loader service instance."""
    return DatasetLoaderService(settings=settings)


def get_claim_understanding_engine(
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> IClaimUnderstandingEngine:
    """Provide claim understanding engine instance."""
    return LLMClaimUnderstandingEngine(settings=settings, cache=cache)


def get_vision_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> IVisionProvider:
    """Provide vision-language model provider instance.

    Uses the production Gemini provider when an API key is configured,
    otherwise falls back to the stub provider.
    """
    from app.engines.vision.providers import GeminiVisionProvider, StubVisionProvider

    if settings.gemini_api_key:
        return GeminiVisionProvider(settings=settings)
    return StubVisionProvider(settings=settings)


def get_vision_analysis_engine(
    provider: Annotated[IVisionProvider, Depends(get_vision_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IVisionAnalysisEngine:
    """Provide vision analysis engine instance."""
    return VisionAnalysisEngine(provider=provider, settings=settings)


def get_image_integrity_engine(
    provider: Annotated[IVisionProvider, Depends(get_vision_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ICacheService, Depends(get_cache_service_connected)],
) -> IImageIntegrityEngine:
    """Provide image integrity engine instance.

    Uses the production Gemini manipulation provider when an API key is
    configured, otherwise falls back to the stub provider.  Results are
    cached in Redis.
    """
    from app.engines.integrity.providers import GeminiManipulationProvider, StubManipulationProvider

    manipulation = GeminiManipulationProvider(settings=settings) if settings.gemini_api_key else StubManipulationProvider()

    return ImageIntegrityEngine(
        vision_provider=provider,
        settings=settings,
        manipulation_provider=manipulation,
        cache=cache,
    )


def get_evidence_requirement_engine(
    dataset_loader: Annotated[IDatasetLoaderService, Depends(get_dataset_loader_service)],
) -> IEvidenceRequirementEngine:
    """Provide evidence requirement engine instance."""
    return EvidenceRequirementEngine(dataset_loader=dataset_loader)


def get_user_history_engine(
    dataset_loader: Annotated[IDatasetLoaderService, Depends(get_dataset_loader_service)],
) -> IUserHistoryEngine:
    """Provide user history engine instance."""
    return UserHistoryEngine(dataset_loader=dataset_loader)


def get_app_settings(request: Request) -> Settings:
    """Retrieve settings from application state."""
    return request.app.state.settings


def get_decision_engine() -> DecisionEngine:
    """Provide the deterministic decision engine instance."""
    return DecisionEngine()
