"""Unit tests for the claim processing orchestrator."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.cache.memory_cache import InMemoryCacheService
from app.config.settings import Settings
from app.engines.interfaces.image_analysis import ImageMetadata
from app.models.claim import Claim, DamageAssessment, VerificationResult
from app.models.pipeline import (
    ClaimDecisionStatus,
    PipelineStageName,
    PipelineStageStatus,
)
from app.orchestrator.claim_processing_orchestrator import ClaimProcessingOrchestrator
from app.orchestrator.output_aggregator import OutputAggregator
from app.orchestrator.pipeline_keys import pipeline_decision_key
from app.orchestrator.pipeline_state_manager import RedisPipelineStateManager


@pytest.fixture
def settings() -> Settings:
    return Settings(pipeline_max_retries=3, pipeline_retry_delay_seconds=0.01)


@pytest.fixture
def cache() -> InMemoryCacheService:
    return InMemoryCacheService()


@pytest.fixture
def claim() -> Claim:
    return Claim(
        policy_number="POL-100",
        claimant_name="Test User",
        image_paths=["img-a.jpg", "img-b.jpg"],
    )


@pytest.fixture
def image_engine() -> AsyncMock:
    engine = AsyncMock()
    engine.validate_image.return_value = True
    engine.preprocess.side_effect = lambda path: f"processed/{path}"
    engine.extract_metadata.return_value = ImageMetadata(
        width=100,
        height=100,
        format="jpeg",
        is_valid=True,
    )
    return engine


@pytest.fixture
def damage_engine() -> AsyncMock:
    engine = AsyncMock()
    engine.batch_detect.return_value = [
        DamageAssessment(severity_score=0.5, damage_type="collision", confidence=0.8),
    ]
    return engine


@pytest.fixture
def evaluator() -> AsyncMock:
    evaluator = AsyncMock()
    evaluator.evaluate.return_value = VerificationResult(is_valid=True, confidence=0.9, flags=[])
    return evaluator


@pytest.fixture
def orchestrator(
    settings: Settings,
    cache: InMemoryCacheService,
    image_engine: AsyncMock,
    damage_engine: AsyncMock,
    evaluator: AsyncMock,
) -> ClaimProcessingOrchestrator:
    state_manager = RedisPipelineStateManager(cache=cache, settings=settings)
    return ClaimProcessingOrchestrator(
        image_engine=image_engine,
        damage_engine=damage_engine,
        evaluator=evaluator,
        cache=cache,
        state_manager=state_manager,
        output_aggregator=OutputAggregator(),
        settings=settings,
    )


def test_pipeline_executes_stages_in_order(
    orchestrator: ClaimProcessingOrchestrator,
    claim: Claim,
    image_engine: AsyncMock,
    damage_engine: AsyncMock,
    evaluator: AsyncMock,
):
    call_log: list[str] = []

    async def track_validate(path: str) -> bool:
        call_log.append("validate")
        return True

    async def track_preprocess(path: str) -> str:
        call_log.append("preprocess")
        return f"processed/{path}"

    async def track_metadata(path: str) -> ImageMetadata:
        call_log.append("metadata")
        return ImageMetadata(width=1, height=1, format="jpeg", is_valid=True)

    async def track_detect(paths: list[str]) -> list[DamageAssessment]:
        call_log.append("detect")
        return [DamageAssessment(severity_score=0.1, confidence=0.5)]

    async def track_evaluate(*args, **kwargs) -> VerificationResult:
        call_log.append("evaluate")
        return VerificationResult(is_valid=True, confidence=0.7)

    image_engine.validate_image.side_effect = track_validate
    image_engine.preprocess.side_effect = track_preprocess
    image_engine.extract_metadata.side_effect = track_metadata
    damage_engine.batch_detect.side_effect = track_detect
    evaluator.evaluate.side_effect = track_evaluate

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is True
    assert decision.status == ClaimDecisionStatus.COMPLETED
    assert decision.verification is not None
    assert decision.verification.is_valid is True
    assert len(decision.engine_outputs.damage_assessments) == 1
    assert decision.execution_time_ms >= 0

    expected = [
        "validate",
        "validate",
        "preprocess",
        "preprocess",
        "metadata",
        "metadata",
        "detect",
        "evaluate",
    ]
    assert call_log == expected


def test_pipeline_state_is_persisted(orchestrator: ClaimProcessingOrchestrator, claim: Claim):
    decision = asyncio.run(orchestrator.process(claim))
    state = asyncio.run(orchestrator.get_state(claim.id))

    assert state is not None
    assert state.status == PipelineStageStatus.COMPLETED
    assert len(state.stages) == 5
    assert all(stage.status == PipelineStageStatus.COMPLETED for stage in state.stages)
    assert decision.pipeline_state.claim_id == claim.id


def test_retry_on_transient_failure(
    settings: Settings,
    cache: InMemoryCacheService,
    claim: Claim,
    damage_engine: AsyncMock,
    evaluator: AsyncMock,
):
    image_engine = AsyncMock()
    attempts = {"count": 0}

    async def flaky_validate(_path: str) -> bool:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("temporary failure")
        return True

    image_engine.validate_image.side_effect = flaky_validate
    image_engine.preprocess.side_effect = lambda path: f"processed/{path}"
    image_engine.extract_metadata.return_value = ImageMetadata(
        width=10, height=10, format="jpeg", is_valid=True
    )

    orchestrator = ClaimProcessingOrchestrator(
        image_engine=image_engine,
        damage_engine=damage_engine,
        evaluator=evaluator,
        cache=cache,
        state_manager=RedisPipelineStateManager(cache=cache, settings=settings),
        output_aggregator=OutputAggregator(),
        settings=settings,
    )

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is True
    validate_record = next(
        stage
        for stage in decision.pipeline_state.stages
        if stage.stage == PipelineStageName.VALIDATE_IMAGES
    )
    assert validate_record.attempt_count == 2


def test_failure_after_max_retries(
    settings: Settings,
    cache: InMemoryCacheService,
    claim: Claim,
    damage_engine: AsyncMock,
    evaluator: AsyncMock,
):
    image_engine = AsyncMock()
    image_engine.validate_image.side_effect = RuntimeError("persistent failure")

    orchestrator = ClaimProcessingOrchestrator(
        image_engine=image_engine,
        damage_engine=damage_engine,
        evaluator=evaluator,
        cache=cache,
        state_manager=RedisPipelineStateManager(cache=cache, settings=settings),
        output_aggregator=OutputAggregator(),
        settings=settings,
    )

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is False
    assert decision.status == ClaimDecisionStatus.FAILED
    assert decision.error is not None
    assert "validate_images" in decision.error


def test_cached_decision_is_returned(
    orchestrator: ClaimProcessingOrchestrator,
    cache: InMemoryCacheService,
    claim: Claim,
):
    first = asyncio.run(orchestrator.process(claim))
    assert first.from_cache is False

    cached = asyncio.run(orchestrator.process(claim))

    assert cached.from_cache is True
    assert cached.status == ClaimDecisionStatus.CACHED
    assert cached.claim_id == claim.id
    assert asyncio.run(cache.get(pipeline_decision_key(claim.id))) is not None


def test_cancel_pipeline(
    orchestrator: ClaimProcessingOrchestrator,
    claim: Claim,
    image_engine: AsyncMock,
):
    original_preprocess = image_engine.preprocess

    async def slow_preprocess(path: str) -> str:
        await orchestrator.cancel(claim.id)
        return await original_preprocess(path)

    image_engine.preprocess.side_effect = slow_preprocess

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is False
    assert decision.status == ClaimDecisionStatus.CANCELLED


def test_execute_alias_returns_claim_decision(orchestrator: ClaimProcessingOrchestrator, claim: Claim):
    decision = asyncio.run(orchestrator.execute(claim))

    assert decision.claim_id == claim.id
    assert isinstance(decision.execution_time_ms, float)
