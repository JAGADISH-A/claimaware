"""Unit tests for the claim processing orchestrator."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.cache.memory_cache import InMemoryCacheService
from app.config.settings import Settings
from app.engines.claim_understanding.models import ClaimUnderstandingResult, ClaimedPart, DamageType
from app.engines.evidence.models import EvidenceRequirementResult, EvidenceStandard
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult
from app.evaluation.decision_engine import DecisionEngine
from app.evaluation.models import DecisionOutputs
from app.models.claim import Claim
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
        claimant_name="Cracked screen on my phone",
        image_paths=["img-a.jpg", "img-b.jpg"],
    )


@pytest.fixture
def mock_claim_understanding() -> AsyncMock:
    engine = AsyncMock()
    engine.understand.return_value = ClaimUnderstandingResult(
        damage_type=DamageType.CRACK,
        claimed_part=ClaimedPart.SCREEN,
        normalized_claim="User reports crack to the screen.",
        confidence=0.9,
        raw_input="Cracked screen on my phone",
        metadata={"source": "llm"},
    )
    return engine


@pytest.fixture
def mock_vision_analysis() -> AsyncMock:
    engine = AsyncMock()
    engine.analyse_with_claim.return_value = VisionAnalysisResult()
    return engine


@pytest.fixture
def mock_image_integrity() -> AsyncMock:
    engine = AsyncMock()
    engine.verify.return_value = ImageIntegrityResult()
    return engine


@pytest.fixture
def mock_evidence_requirement() -> AsyncMock:
    engine = AsyncMock()
    engine.evaluate.return_value = EvidenceRequirementResult(
        evidence_standard_met=EvidenceStandard.MET,
        evidence_standard_met_reason="Requirement matched.",
    )
    return engine


@pytest.fixture
def mock_user_history() -> AsyncMock:
    engine = AsyncMock()
    engine.assess.return_value = UserHistoryResult()
    return engine


@pytest.fixture
def mock_decision_engine() -> AsyncMock:
    engine = AsyncMock()
    engine.evaluate.return_value = DecisionOutputs(
        evidence_standard_met="true",
        evidence_standard_met_reason="Evidence standard met.",
        risk_flags="none",
        issue_type="crack",
        object_part="screen",
        claim_status="supported",
        claim_status_justification="Claimed damage matches detected damage.",
        supporting_image_ids="img-a.jpg;img-b.jpg",
        valid_image="true",
        severity="medium",
    )
    return engine


@pytest.fixture
def orchestrator(
    settings: Settings,
    cache: InMemoryCacheService,
    mock_claim_understanding: AsyncMock,
    mock_vision_analysis: AsyncMock,
    mock_image_integrity: AsyncMock,
    mock_evidence_requirement: AsyncMock,
    mock_user_history: AsyncMock,
    mock_decision_engine: AsyncMock,
) -> ClaimProcessingOrchestrator:
    state_manager = RedisPipelineStateManager(cache=cache, settings=settings)
    return ClaimProcessingOrchestrator(
        claim_understanding_engine=mock_claim_understanding,
        vision_analysis_engine=mock_vision_analysis,
        image_integrity_engine=mock_image_integrity,
        evidence_requirement_engine=mock_evidence_requirement,
        user_history_engine=mock_user_history,
        decision_engine=mock_decision_engine,
        cache=cache,
        state_manager=state_manager,
        output_aggregator=OutputAggregator(),
        settings=settings,
    )


def test_pipeline_executes_stages_in_order(
    orchestrator: ClaimProcessingOrchestrator,
    claim: Claim,
    mock_claim_understanding: AsyncMock,
    mock_vision_analysis: AsyncMock,
    mock_image_integrity: AsyncMock,
    mock_evidence_requirement: AsyncMock,
    mock_user_history: AsyncMock,
    mock_decision_engine: AsyncMock,
):
    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is True
    assert decision.status == ClaimDecisionStatus.COMPLETED
    assert decision.engine_outputs.decision is not None
    assert decision.execution_time_ms >= 0

    mock_claim_understanding.understand.assert_called_once()
    mock_vision_analysis.analyse_with_claim.assert_called_once()
    mock_image_integrity.verify.assert_called_once()
    mock_evidence_requirement.evaluate.assert_called_once()
    mock_user_history.assess.assert_called_once()
    mock_decision_engine.evaluate.assert_called_once()


def test_pipeline_state_is_persisted(orchestrator: ClaimProcessingOrchestrator, claim: Claim):
    decision = asyncio.run(orchestrator.process(claim))
    state = asyncio.run(orchestrator.get_state(claim.id))

    assert state is not None
    assert state.status == PipelineStageStatus.COMPLETED
    assert len(state.stages) == 6
    assert all(stage.status == PipelineStageStatus.COMPLETED for stage in state.stages)
    assert decision.pipeline_state.claim_id == claim.id


def test_retry_on_transient_failure(
    settings: Settings,
    cache: InMemoryCacheService,
    claim: Claim,
    mock_vision_analysis: AsyncMock,
    mock_image_integrity: AsyncMock,
    mock_evidence_requirement: AsyncMock,
    mock_user_history: AsyncMock,
    mock_decision_engine: AsyncMock,
):
    mock_claim_understanding = AsyncMock()
    attempts = {"count": 0}

    async def flaky_understand(claim_text):
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("temporary failure")
        return ClaimUnderstandingResult(
            damage_type=DamageType.CRACK,
            claimed_part=ClaimedPart.SCREEN,
            normalized_claim="User reports crack to the screen.",
            confidence=0.9,
            raw_input=claim_text,
            metadata={"source": "llm"},
        )

    mock_claim_understanding.understand.side_effect = flaky_understand

    orchestrator = ClaimProcessingOrchestrator(
        claim_understanding_engine=mock_claim_understanding,
        vision_analysis_engine=mock_vision_analysis,
        image_integrity_engine=mock_image_integrity,
        evidence_requirement_engine=mock_evidence_requirement,
        user_history_engine=mock_user_history,
        decision_engine=mock_decision_engine,
        cache=cache,
        state_manager=RedisPipelineStateManager(cache=cache, settings=settings),
        output_aggregator=OutputAggregator(),
        settings=settings,
    )

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is True
    understand_record = next(
        stage
        for stage in decision.pipeline_state.stages
        if stage.stage == PipelineStageName.UNDERSTAND_CLAIM
    )
    assert understand_record.attempt_count == 2


def test_failure_after_max_retries(
    settings: Settings,
    cache: InMemoryCacheService,
    claim: Claim,
    mock_vision_analysis: AsyncMock,
    mock_image_integrity: AsyncMock,
    mock_evidence_requirement: AsyncMock,
    mock_user_history: AsyncMock,
    mock_decision_engine: AsyncMock,
):
    mock_claim_understanding = AsyncMock()
    mock_claim_understanding.understand.side_effect = RuntimeError("persistent failure")

    orchestrator = ClaimProcessingOrchestrator(
        claim_understanding_engine=mock_claim_understanding,
        vision_analysis_engine=mock_vision_analysis,
        image_integrity_engine=mock_image_integrity,
        evidence_requirement_engine=mock_evidence_requirement,
        user_history_engine=mock_user_history,
        decision_engine=mock_decision_engine,
        cache=cache,
        state_manager=RedisPipelineStateManager(cache=cache, settings=settings),
        output_aggregator=OutputAggregator(),
        settings=settings,
    )

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is False
    assert decision.status == ClaimDecisionStatus.FAILED
    assert decision.error is not None
    assert "understand_claim" in decision.error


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
    mock_claim_understanding: AsyncMock,
):
    original = mock_claim_understanding.understand

    async def slow_understand(claim_text):
        await orchestrator.cancel(claim.id)
        return await original(claim_text)

    mock_claim_understanding.understand.side_effect = slow_understand

    decision = asyncio.run(orchestrator.process(claim))

    assert decision.success is False
    assert decision.status == ClaimDecisionStatus.CANCELLED


def test_execute_alias_returns_claim_decision(orchestrator: ClaimProcessingOrchestrator, claim: Claim):
    decision = asyncio.run(orchestrator.execute(claim))

    assert decision.claim_id == claim.id
    assert isinstance(decision.execution_time_ms, float)
