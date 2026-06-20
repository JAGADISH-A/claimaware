"""Tests for the processing service."""

import asyncio
import platform
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.config.settings import Settings
from app.engines.claim_understanding.models import ClaimUnderstandingResult, ClaimedPart, DamageType
from app.engines.evidence.models import EvidenceRequirementResult, EvidenceStandard
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult
from app.evaluation.models import DecisionOutputs
from app.models.claim import Claim
from app.models.datasets.records import ClaimRecord
from app.models.pipeline import ClaimDecisionStatus
from app.orchestrator.claim_processing_orchestrator import ClaimProcessingOrchestrator
from app.orchestrator.output_aggregator import OutputAggregator
from app.orchestrator.pipeline_state_manager import RedisPipelineStateManager
from app.cache.memory_cache import InMemoryCacheService
from app.services.processing_service import ProcessingService

IS_WINDOWS = platform.system() == "Windows"


@pytest.fixture
def settings() -> Settings:
    fixture_dir = Path(__file__).parent / "fixtures" / "data"
    return Settings(
        dataset_dir=fixture_dir,
        pipeline_max_retries=1,
        pipeline_retry_delay_seconds=0.0,
    )


@pytest.fixture
def cache() -> InMemoryCacheService:
    return InMemoryCacheService()


def _build_mock_orchestrator(cache, settings):
    """Build an orchestrator with mock engines that return sensible defaults."""
    understanding = AsyncMock()
    understanding.understand.return_value = ClaimUnderstandingResult(
        damage_type=DamageType.CRACK,
        claimed_part=ClaimedPart.SCREEN,
        normalized_claim="User reports crack to the screen.",
        confidence=0.9,
        raw_input="My car front bumper is dented.",
        metadata={"source": "llm"},
    )

    vision = AsyncMock()
    vision.analyse_with_claim.return_value = VisionAnalysisResult()

    integrity = AsyncMock()
    integrity.verify.return_value = ImageIntegrityResult()

    evidence = AsyncMock()
    evidence.evaluate.return_value = EvidenceRequirementResult(
        evidence_standard_met=EvidenceStandard.MET,
        evidence_standard_met_reason="Requirement matched.",
    )

    history = AsyncMock()
    history.assess.return_value = UserHistoryResult()

    from app.evaluation.decision_engine import DecisionEngine
    decision_engine = AsyncMock()
    decision_engine.evaluate.return_value = DecisionOutputs(
        evidence_standard_met="true",
        evidence_standard_met_reason="Met.",
        risk_flags="none",
        issue_type="crack",
        object_part="screen",
        claim_status="supported",
        claim_status_justification="Damage confirmed.",
        supporting_image_ids="img1.jpg",
        valid_image="true",
        severity="medium",
    )

    state_manager = RedisPipelineStateManager(cache=cache, settings=settings)

    return ClaimProcessingOrchestrator(
        claim_understanding_engine=understanding,
        vision_analysis_engine=vision,
        image_integrity_engine=integrity,
        evidence_requirement_engine=evidence,
        user_history_engine=history,
        decision_engine=decision_engine,
        cache=cache,
        state_manager=state_manager,
        output_aggregator=OutputAggregator(),
        settings=settings,
    )


def test_process_single_claim(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-001",
        image_paths=["damage_001.jpg"],
        user_claim="My car front bumper is dented.",
        claim_object="car",
    )

    output = asyncio.run(service.process_single(record))

    assert output.user_id == "CLM-001"
    assert output.claim_status == "supported"


def test_claim_record_to_claim(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-001",
        image_paths=["img1.jpg", "img2.jpg"],
        user_claim="Cracked screen.",
        claim_object="laptop",
    )

    claim = service._claim_record_to_claim(record)

    assert claim.policy_number == "CLM-001"
    assert claim.claimant_name == "Cracked screen."
    expected_dir = settings.dataset_dir.resolve()
    assert claim.image_paths == [
        str(expected_dir / "img1.jpg"),
        str(expected_dir / "img2.jpg"),
    ]


def test_claim_record_to_claim_relative_nested_path(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-002",
        image_paths=["images/test/case_001/img_1.jpg"],
        user_claim="Dented bumper.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)

    expected = str(settings.dataset_dir.resolve() / "images/test/case_001/img_1.jpg")
    assert claim.image_paths == [expected]


def test_claim_record_to_claim_absolute_path_unchanged(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    abs_path = r"C:\images\img_1.jpg" if IS_WINDOWS else "/tmp/photos/img_1.jpg"

    record = ClaimRecord(
        user_id="CLM-003",
        image_paths=[abs_path],
        user_claim="Cracked screen.",
        claim_object="laptop",
    )

    claim = service._claim_record_to_claim(record)

    assert claim.image_paths == [abs_path]


def test_claim_record_to_claim_mixed_paths(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    abs_path = r"C:\images\absolute.jpg" if IS_WINDOWS else "/tmp/absolute.jpg"

    record = ClaimRecord(
        user_id="CLM-004",
        image_paths=["images/relative.jpg", abs_path],
        user_claim="Scratched door.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)

    expected_dir = settings.dataset_dir.resolve()
    assert claim.image_paths == [
        str((expected_dir / "images/relative.jpg").resolve()),
        abs_path,
    ]


def test_claim_record_to_claim_empty_images(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-005",
        image_paths=[],
        user_claim="No images.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)
    assert claim.image_paths == []


def test_claim_record_to_claim_windows_absolute_path(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-006",
        image_paths=[r"C:\images\img_1.jpg"],
        user_claim="Cracked screen.",
        claim_object="laptop",
    )

    claim = service._claim_record_to_claim(record)

    assert claim.image_paths == [r"C:\images\img_1.jpg"]


def test_claim_record_to_claim_relative_with_dot_and_dotdot(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-007",
        image_paths=["images/../images/img_1.jpg", "./images/img_2.jpg"],
        user_claim="Dented bumper.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)

    expected_dir = settings.dataset_dir.resolve()
    assert claim.image_paths == [
        str((expected_dir / "images/../images/img_1.jpg").resolve()),
        str((expected_dir / "./images/img_2.jpg").resolve()),
    ]


def test_claim_record_to_claim_multiple_relative_paths(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-008",
        image_paths=["img1.jpg", "images/img2.jpg", "data/../img3.jpg"],
        user_claim="Multiple images.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)

    expected_dir = settings.dataset_dir.resolve()
    assert claim.image_paths == [
        str((expected_dir / "img1.jpg").resolve()),
        str((expected_dir / "images/img2.jpg").resolve()),
        str((expected_dir / "data/../img3.jpg").resolve()),
    ]


def test_claim_record_to_claim_root_relative_not_absolute(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(
        user_id="CLM-009",
        image_paths=["\\images\\img_1.jpg"],
        user_claim="Root relative path.",
        claim_object="car",
    )

    claim = service._claim_record_to_claim(record)

    expected_dir = settings.dataset_dir.resolve()
    assert claim.image_paths == [
        str((expected_dir / "\\images\\img_1.jpg").resolve()),
    ]


def test_error_output_for_failed_claim(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(user_id="CLM-ERR", image_paths=[], user_claim="test", claim_object="car")
    output = service._error_output(record)

    assert output.user_id == "CLM-ERR"
    assert output.claim_status == "not_enough_information"
    assert output.valid_image == "false"


def test_decision_to_output_with_decision(settings: Settings, cache: InMemoryCacheService):
    orchestrator = _build_mock_orchestrator(cache, settings)
    service = ProcessingService(orchestrator=orchestrator, settings=settings)

    record = ClaimRecord(user_id="U1", image_paths=[], user_claim="", claim_object="car")
    claim = Claim(policy_number="U1", claimant_name="test", image_paths=[])
    decision = asyncio.run(orchestrator.process(claim))

    output = service._decision_to_output(record, decision)
    assert output.user_id == "U1"
    assert output.claim_status == "supported"
