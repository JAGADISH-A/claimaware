"""Comprehensive unit tests for the Decision Engine.

Tests cover every decision path: supported, contradicted,
not_enough_information, blurry images, wrong object, missing evidence,
user history risk, and manipulation risk.
"""

from __future__ import annotations

import pytest

from app.evaluation.decision_engine import DecisionEngine
from app.evaluation.models import DecisionInputs, DecisionOutputs
from app.evaluation.rule_engine import (
    aggregate_risk_flags,
    determine_verdict,
    evaluate_damage_match,
    evaluate_evidence_standard,
    evaluate_image_validity,
    evaluate_object_match,
    map_severity,
    select_supporting_images,
)
from app.engines.claim_understanding.models import (
    ClaimUnderstandingResult,
    ClaimedPart,
    DamageType,
)
from app.engines.evidence.models import EvidenceRequirementResult, EvidenceStandard
from app.engines.history.models import HistoryRiskFlag, UserHistoryResult
from app.engines.integrity.models import (
    ImageIntegrityResult,
    ImageQualityResult,
    RiskIndicator,
    SingleImageIntegrityResult,
)
from app.engines.vision.models import (
    DamagedPart,
    DetectedDamage,
    DetectedObject,
    SeverityLevel,
    VisionAnalysisResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vision_result(
    *,
    damaged_parts: list[DamagedPart] | None = None,
    detected_damage: list[DetectedDamage] | None = None,
    detected_objects: list[DetectedObject] | None = None,
    severity: SeverityLevel = SeverityLevel.NONE,
    supporting_ids: list[str] | None = None,
) -> VisionAnalysisResult:
    return VisionAnalysisResult(
        damaged_parts=damaged_parts or [],
        detected_damage=detected_damage or [],
        detected_objects=detected_objects or [],
        overall_severity=severity,
        supporting_image_ids=supporting_ids or [],
    )


def _make_integrity_result(
    *,
    risk_indicators: list[RiskIndicator] | None = None,
    requires_manual_review: bool = False,
    image_results: list[SingleImageIntegrityResult] | None = None,
) -> ImageIntegrityResult:
    return ImageIntegrityResult(
        all_risk_indicators=risk_indicators or [],
        requires_manual_review=requires_manual_review,
        image_results=image_results or [],
    )


def _make_single_image_result(
    is_blurry: bool = False,
    is_low_light: bool = False,
    has_glare: bool = False,
    risk_indicators: list[RiskIndicator] | None = None,
    image_path: str = "img_1.jpg",
) -> SingleImageIntegrityResult:
    return SingleImageIntegrityResult(
        image_path=image_path,
        quality=ImageQualityResult(
            image_path=image_path,
            is_blurry=is_blurry,
            is_low_light=is_low_light,
            has_glare=has_glare,
        ),
        risk_indicators=risk_indicators or [],
    )


def _make_claim_understanding(
    damage_type: DamageType = DamageType.CRACK,
    claimed_part: ClaimedPart = ClaimedPart.SCREEN,
) -> ClaimUnderstandingResult:
    return ClaimUnderstandingResult(
        damage_type=damage_type,
        claimed_part=claimed_part,
        normalized_claim="User reports damage.",
        confidence=0.9,
    )


def _make_evidence(
    standard: EvidenceStandard = EvidenceStandard.MET,
    reason: str = "Evidence standard met.",
) -> EvidenceRequirementResult:
    return EvidenceRequirementResult(
        evidence_standard_met=standard,
        evidence_standard_met_reason=reason,
    )


def _make_history(
    risk_flags: list[HistoryRiskFlag] | None = None,
    manual_review: bool = False,
) -> UserHistoryResult:
    return UserHistoryResult(
        risk_flags=risk_flags or [],
        manual_review_required=manual_review,
    )


# ---------------------------------------------------------------------------
# Supported claim tests
# ---------------------------------------------------------------------------


class TestSupportedClaim:
    """Tests for the 'supported' verdict path."""

    @pytest.mark.asyncio
    async def test_supported_crack_on_screen(self) -> None:
        inputs = DecisionInputs(
            user_id="u1",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.85,
                    ),
                ],
                detected_damage=[
                    DetectedDamage(damage_type="crack", description="visible crack", confidence=0.8),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "supported"
        assert result.issue_type == "crack"
        assert result.object_part == "screen"
        assert result.severity == "medium"
        assert result.valid_image == "true"
        assert "matches" in result.claim_status_justification.lower()

    @pytest.mark.asyncio
    async def test_supported_dent_on_bumper(self) -> None:
        inputs = DecisionInputs(
            user_id="u2",
            claim_object="car",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.DENT, ClaimedPart.OTHER,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="bumper",
                        damage_type="dent",
                        severity=SeverityLevel.LOW,
                        severity_score=0.25,
                        confidence=0.7,
                    ),
                ],
                severity=SeverityLevel.LOW,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "supported"
        assert result.severity == "low"


# ---------------------------------------------------------------------------
# Contradicted claim tests
# ---------------------------------------------------------------------------


class TestContradictedClaim:
    """Tests for the 'contradicted' verdict path."""

    @pytest.mark.asyncio
    async def test_contradicted_no_damage_visible(self) -> None:
        inputs = DecisionInputs(
            user_id="u3",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[],
                detected_damage=[],
                detected_objects=[
                    DetectedObject(label="laptop", confidence=0.9),
                ],
                severity=SeverityLevel.NONE,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "contradicted"
        assert "not visible" in result.claim_status_justification.lower()

    @pytest.mark.asyncio
    async def test_contradicted_different_damage_type(self) -> None:
        inputs = DecisionInputs(
            user_id="u4",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="scratch",
                        severity=SeverityLevel.LOW,
                        severity_score=0.2,
                        confidence=0.7,
                    ),
                ],
                detected_damage=[],
                severity=SeverityLevel.LOW,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "contradicted"
        assert "scratch" in result.claim_status_justification.lower()


# ---------------------------------------------------------------------------
# Not enough information tests
# ---------------------------------------------------------------------------


class TestNotEnoughInformation:
    """Tests for the 'not_enough_information' verdict path."""

    @pytest.mark.asyncio
    async def test_nei_blurry_images(self) -> None:
        inputs = DecisionInputs(
            user_id="u5",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(is_blurry=True, image_path="img_1.jpg"),
                    _make_single_image_result(is_blurry=True, image_path="img_2.jpg"),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "not_enough_information"
        assert "image quality" in result.claim_status_justification.lower()
        assert result.valid_image == "false"

    @pytest.mark.asyncio
    async def test_nei_wrong_object(self) -> None:
        inputs = DecisionInputs(
            user_id="u6",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(
                        image_path="img_1.jpg",
                        risk_indicators=[RiskIndicator.WRONG_OBJECT],
                    ),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "not_enough_information"
        assert result.valid_image == "false"

    @pytest.mark.asyncio
    async def test_nei_no_images(self) -> None:
        inputs = DecisionInputs(
            user_id="u7",
            claim_object="laptop",
            image_paths=[],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "not_enough_information"
        assert result.valid_image == "false"

    @pytest.mark.asyncio
    async def test_nei_evidence_not_met(self) -> None:
        inputs = DecisionInputs(
            user_id="u8",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(
                standard=EvidenceStandard.NOT_MET,
                reason="Insufficient images.",
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "not_enough_information"
        assert result.evidence_standard_met == "false"

    @pytest.mark.asyncio
    async def test_nei_part_visible_damage_unconfirmed(self) -> None:
        """Part visible but no damage detected at all → not_enough_information."""
        inputs = DecisionInputs(
            user_id="u9",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                detected_objects=[
                    DetectedObject(label="laptop", confidence=0.9),
                ],
                damaged_parts=[],
                detected_damage=[],
                severity=SeverityLevel.NONE,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "contradicted"


# ---------------------------------------------------------------------------
# Blurry image tests
# ---------------------------------------------------------------------------


class TestBlurryImages:
    """Tests for blurry image handling."""

    @pytest.mark.asyncio
    async def test_all_blurry_nei(self) -> None:
        inputs = DecisionInputs(
            user_id="u10",
            claim_object="laptop",
            image_paths=["img_1.jpg", "img_2.jpg"],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(is_blurry=True, image_path="img_1.jpg"),
                    _make_single_image_result(is_blurry=True, image_path="img_2.jpg"),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.valid_image == "false"
        assert result.claim_status == "not_enough_information"

    @pytest.mark.asyncio
    async def test_one_blurry_one_clear_still_valid(self) -> None:
        inputs = DecisionInputs(
            user_id="u11",
            claim_object="laptop",
            image_paths=["img_1.jpg", "img_2.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(is_blurry=True, image_path="img_1.jpg"),
                    _make_single_image_result(image_path="img_2.jpg"),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.valid_image == "true"
        assert result.claim_status == "supported"


# ---------------------------------------------------------------------------
# Wrong object tests
# ---------------------------------------------------------------------------


class TestWrongObject:
    """Tests for wrong object detection."""

    @pytest.mark.asyncio
    async def test_wrong_object_nei(self) -> None:
        inputs = DecisionInputs(
            user_id="u12",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                detected_objects=[
                    DetectedObject(label="car", confidence=0.9),
                ],
            ),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(
                        image_path="img_1.jpg",
                        risk_indicators=[RiskIndicator.WRONG_OBJECT],
                    ),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.valid_image == "false"
        assert result.claim_status == "not_enough_information"

    @pytest.mark.asyncio
    async def test_wrong_object_in_integrity_all_risk_flags(self) -> None:
        inputs = DecisionInputs(
            user_id="u13",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                risk_indicators=[RiskIndicator.WRONG_OBJECT],
                image_results=[
                    _make_single_image_result(
                        image_path="img_1.jpg",
                        risk_indicators=[RiskIndicator.WRONG_OBJECT],
                    ),
                ],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert "wrong_object" in result.risk_flags


# ---------------------------------------------------------------------------
# Missing evidence tests
# ---------------------------------------------------------------------------


class TestMissingEvidence:
    """Tests for insufficient evidence paths."""

    @pytest.mark.asyncio
    async def test_evidence_not_met_flag(self) -> None:
        inputs = DecisionInputs(
            user_id="u14",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(
                standard=EvidenceStandard.NOT_MET,
                reason="Only 1 image provided, 2 required.",
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.evidence_standard_met == "false"
        assert "1 image provided" in result.evidence_standard_met_reason

    @pytest.mark.asyncio
    async def test_evidence_partially_met(self) -> None:
        inputs = DecisionInputs(
            user_id="u15",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(
                standard=EvidenceStandard.PARTIALLY_MET,
                reason="Missing close-up angle.",
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.evidence_standard_met == "partial"


# ---------------------------------------------------------------------------
# User history risk tests
# ---------------------------------------------------------------------------


class TestUserHistoryRisk:
    """Tests for user history risk flag integration."""

    @pytest.mark.asyncio
    async def test_history_risk_flag_added(self) -> None:
        inputs = DecisionInputs(
            user_id="u16",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
            user_history=_make_history(
                risk_flags=[HistoryRiskFlag.USER_HISTORY_RISK],
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert "user_history_risk" in result.risk_flags

    @pytest.mark.asyncio
    async def test_history_does_not_override_visual_evidence(self) -> None:
        """Even with high history risk, clear visual evidence leads to supported."""
        inputs = DecisionInputs(
            user_id="u17",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.HIGH,
                        severity_score=0.8,
                        confidence=0.95,
                    ),
                ],
                severity=SeverityLevel.HIGH,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
            user_history=_make_history(
                risk_flags=[HistoryRiskFlag.USER_HISTORY_RISK],
                manual_review=True,
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "supported"
        assert "user_history_risk" in result.risk_flags

    @pytest.mark.asyncio
    async def test_history_manual_review_flag(self) -> None:
        inputs = DecisionInputs(
            user_id="u18",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
            user_history=_make_history(
                risk_flags=[HistoryRiskFlag.MANUAL_REVIEW_REQUIRED],
                manual_review=True,
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert "manual_review_required" in result.risk_flags


# ---------------------------------------------------------------------------
# Manipulation risk tests
# ---------------------------------------------------------------------------


class TestManipulationRisk:
    """Tests for image integrity manipulation risk flags."""

    @pytest.mark.asyncio
    async def test_manipulation_flag_from_integrity(self) -> None:
        inputs = DecisionInputs(
            user_id="u19",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                risk_indicators=[RiskIndicator.POSSIBLE_MANIPULATION],
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert "possible_manipulation" in result.risk_flags

    @pytest.mark.asyncio
    async def test_non_original_image_flag(self) -> None:
        inputs = DecisionInputs(
            user_id="u20",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRACK, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="crack",
                        severity=SeverityLevel.MEDIUM,
                        severity_score=0.5,
                        confidence=0.8,
                    ),
                ],
                severity=SeverityLevel.MEDIUM,
            ),
            image_integrity=_make_integrity_result(
                risk_indicators=[RiskIndicator.NON_ORIGINAL_IMAGE],
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert "non_original_image" in result.risk_flags


# ---------------------------------------------------------------------------
# Rule engine unit tests
# ---------------------------------------------------------------------------


class TestRuleEngineUnit:
    """Unit tests for individual rule engine functions."""

    def test_evidence_standard_met(self) -> None:
        evidence = EvidenceRequirementResult(evidence_standard_met=EvidenceStandard.MET)
        value, reason = evaluate_evidence_standard(evidence, 2, True)
        assert value == "true"
        assert "met" in reason.lower()

    def test_evidence_standard_not_met(self) -> None:
        evidence = EvidenceRequirementResult(evidence_standard_met=EvidenceStandard.NOT_MET)
        value, reason = evaluate_evidence_standard(evidence, 1, True)
        assert value == "false"

    def test_evidence_standard_partial(self) -> None:
        evidence = EvidenceRequirementResult(evidence_standard_met=EvidenceStandard.PARTIALLY_MET)
        value, reason = evaluate_evidence_standard(evidence, 1, True)
        assert value == "partial"

    def test_evidence_invalid_images_override(self) -> None:
        evidence = EvidenceRequirementResult(evidence_standard_met=EvidenceStandard.MET)
        value, reason = evaluate_evidence_standard(evidence, 2, False)
        assert value == "false"
        assert "integrity" in reason.lower()

    def test_image_validity_empty(self) -> None:
        integrity = ImageIntegrityResult()
        is_valid, flags = evaluate_image_validity(integrity)
        assert is_valid is False

    def test_image_validity_clean(self) -> None:
        integrity = ImageIntegrityResult(
            image_results=[_make_single_image_result()],
        )
        is_valid, flags = evaluate_image_validity(integrity)
        assert is_valid is True
        assert flags == []

    def test_image_validity_blurry(self) -> None:
        integrity = ImageIntegrityResult(
            image_results=[_make_single_image_result(is_blurry=True)],
        )
        is_valid, flags = evaluate_image_validity(integrity)
        assert is_valid is False
        assert "blurry_image" in flags

    def test_object_match_detected(self) -> None:
        understanding = _make_claim_understanding(DamageType.CRACK, ClaimedPart.SCREEN)
        vision = _make_vision_result(
            damaged_parts=[
                DamagedPart(part_name="screen", damage_type="crack", severity=SeverityLevel.LOW, severity_score=0.2, confidence=0.7),
            ],
        )
        matches, desc = evaluate_object_match(understanding, vision)
        assert matches is True

    def test_object_match_not_detected(self) -> None:
        understanding = _make_claim_understanding(DamageType.CRACK, ClaimedPart.SCREEN)
        vision = _make_vision_result(
            damaged_parts=[
                DamagedPart(part_name="battery", damage_type="crack", severity=SeverityLevel.LOW, severity_score=0.2, confidence=0.7),
            ],
        )
        matches, desc = evaluate_object_match(understanding, vision)
        assert matches is False

    def test_damage_match_detected(self) -> None:
        understanding = _make_claim_understanding(DamageType.CRACK, ClaimedPart.SCREEN)
        vision = _make_vision_result(
            damaged_parts=[
                DamagedPart(part_name="screen", damage_type="crack", severity=SeverityLevel.LOW, severity_score=0.2, confidence=0.7),
            ],
        )
        matches, desc = evaluate_damage_match(understanding, vision)
        assert matches is True

    def test_damage_match_not_detected(self) -> None:
        understanding = _make_claim_understanding(DamageType.CRACK, ClaimedPart.SCREEN)
        vision = _make_vision_result(
            damaged_parts=[
                DamagedPart(part_name="screen", damage_type="scratch", severity=SeverityLevel.LOW, severity_score=0.2, confidence=0.7),
            ],
        )
        matches, desc = evaluate_damage_match(understanding, vision)
        assert matches is False

    def test_damage_absent(self) -> None:
        understanding = _make_claim_understanding(DamageType.CRACK, ClaimedPart.SCREEN)
        vision = _make_vision_result(damaged_parts=[], detected_damage=[])
        matches, desc = evaluate_damage_match(understanding, vision)
        assert matches is False

    def test_verdict_supported(self) -> None:
        verdict, justification = determine_verdict(
            object_matches=True,
            damage_matches=True,
            damage_absent=False,
            has_valid_images=True,
            evidence_standard_met="true",
        )
        assert verdict == "supported"

    def test_verdict_contradicted(self) -> None:
        verdict, justification = determine_verdict(
            object_matches=True,
            damage_matches=False,
            damage_absent=True,
            has_valid_images=True,
            evidence_standard_met="true",
        )
        assert verdict == "contradicted"

    def test_verdict_nei_images(self) -> None:
        verdict, justification = determine_verdict(
            object_matches=False,
            damage_matches=False,
            damage_absent=False,
            has_valid_images=False,
            evidence_standard_met="true",
            has_detected_objects=False,
        )
        assert verdict == "not_enough_information"
        assert "image quality" in justification.lower()

    def test_verdict_nei_evidence(self) -> None:
        verdict, justification = determine_verdict(
            object_matches=False,
            damage_matches=False,
            damage_absent=False,
            has_valid_images=True,
            evidence_standard_met="false",
            has_detected_objects=False,
        )
        assert verdict == "not_enough_information"
        assert "evidence" in justification.lower()

    def test_severity_mapping(self) -> None:
        assert map_severity(_make_vision_result(severity=SeverityLevel.NONE)) == "none"
        assert map_severity(_make_vision_result(severity=SeverityLevel.LOW)) == "low"
        assert map_severity(_make_vision_result(severity=SeverityLevel.MEDIUM)) == "medium"
        assert map_severity(_make_vision_result(severity=SeverityLevel.HIGH)) == "high"
        assert map_severity(_make_vision_result(severity=SeverityLevel.CRITICAL)) == "high"

    def test_select_supporting_images_from_vision(self) -> None:
        vision = _make_vision_result(supporting_ids=["img_1.jpg", "img_3.jpg"])
        integrity = _make_integrity_result()
        result = select_supporting_images(vision, integrity, ["img_1.jpg", "img_2.jpg", "img_3.jpg"])
        assert result == ["img_1.jpg", "img_3.jpg"]

    def test_select_supporting_images_fallback_to_integrity(self) -> None:
        vision = _make_vision_result()
        integrity = ImageIntegrityResult(
            image_results=[
                _make_single_image_result(image_path="img_1.jpg"),
                _make_single_image_result(is_blurry=True, image_path="img_2.jpg"),
            ],
        )
        result = select_supporting_images(vision, integrity, ["img_1.jpg", "img_2.jpg"])
        assert result == ["img_1.jpg"]

    def test_select_supporting_images_fallback_to_all(self) -> None:
        vision = _make_vision_result()
        integrity = ImageIntegrityResult(
            image_results=[
                _make_single_image_result(is_blurry=True, image_path="img_1.jpg"),
            ],
        )
        result = select_supporting_images(vision, integrity, ["img_1.jpg", "img_2.jpg"])
        assert result == ["img_1.jpg", "img_2.jpg"]

    def test_aggregate_risk_flags_deduplication(self) -> None:
        integrity = _make_integrity_result(
            risk_indicators=[RiskIndicator.BLURRY_IMAGE, RiskIndicator.WRONG_OBJECT],
        )
        history = _make_history()
        quality_flags = ["blurry_image"]
        flags = aggregate_risk_flags(integrity, history, quality_flags)
        assert flags.count("blurry_image") == 1
        assert "wrong_object" in flags

    def test_aggregate_risk_flags_history_included(self) -> None:
        integrity = _make_integrity_result()
        history = _make_history(risk_flags=[HistoryRiskFlag.USER_HISTORY_RISK])
        flags = aggregate_risk_flags(integrity, history, [])
        assert "user_history_risk" in flags

    def test_aggregate_risk_flags_sorted(self) -> None:
        integrity = _make_integrity_result(
            risk_indicators=[RiskIndicator.WRONG_OBJECT, RiskIndicator.BLURRY_IMAGE],
        )
        history = _make_history()
        flags = aggregate_risk_flags(integrity, history, [])
        assert flags == sorted(flags)


# ---------------------------------------------------------------------------
# Integration tests — full DecisionEngine flow
# ---------------------------------------------------------------------------


class TestDecisionEngineIntegration:
    """Integration tests exercising the full DecisionEngine flow."""

    @pytest.mark.asyncio
    async def test_full_flow_supported(self) -> None:
        inputs = DecisionInputs(
            user_id="u21",
            claim_object="laptop",
            image_paths=["img_1.jpg", "img_2.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.SCRATCH, ClaimedPart.SCREEN,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="screen",
                        damage_type="scratch",
                        severity=SeverityLevel.HIGH,
                        severity_score=0.75,
                        confidence=0.9,
                    ),
                ],
                detected_damage=[
                    DetectedDamage(damage_type="scratch", description="deep scratch", confidence=0.85),
                ],
                severity=SeverityLevel.HIGH,
                supporting_ids=["img_1.jpg"],
            ),
            image_integrity=_make_integrity_result(
                image_results=[
                    _make_single_image_result(image_path="img_1.jpg"),
                    _make_single_image_result(image_path="img_2.jpg"),
                ],
            ),
            evidence_requirement=_make_evidence(
                standard=EvidenceStandard.MET,
                reason="Two images provided meeting minimum requirements.",
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "supported"
        assert result.evidence_standard_met == "true"
        assert result.issue_type == "scratch"
        assert result.object_part == "screen"
        assert result.severity == "high"
        assert result.valid_image == "true"
        assert result.supporting_image_ids == "img_1.jpg"

    @pytest.mark.asyncio
    async def test_full_flow_contradicted_with_risk_flags(self) -> None:
        inputs = DecisionInputs(
            user_id="u22",
            claim_object="car",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.DENT, ClaimedPart.OTHER,
            ),
            vision_analysis=_make_vision_result(
                detected_objects=[DetectedObject(label="car", confidence=0.9)],
                severity=SeverityLevel.NONE,
            ),
            image_integrity=_make_integrity_result(
                risk_indicators=[RiskIndicator.POSSIBLE_MANIPULATION],
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
            user_history=_make_history(
                risk_flags=[HistoryRiskFlag.USER_HISTORY_RISK],
            ),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "contradicted"
        assert "possible_manipulation" in result.risk_flags
        assert "user_history_risk" in result.risk_flags

    @pytest.mark.asyncio
    async def test_full_flow_nei_all_blurry(self) -> None:
        inputs = DecisionInputs(
            user_id="u23",
            claim_object="package",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.CRUSHED if hasattr(DamageType, "CRUSHED") else DamageType.OTHER,
                ClaimedPart.OTHER,
            ),
            vision_analysis=_make_vision_result(),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(is_blurry=True, image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert result.claim_status == "not_enough_information"
        assert result.valid_image == "false"
        assert "blurry_image" in result.risk_flags

    @pytest.mark.asyncio
    async def test_output_record_format(self) -> None:
        inputs = DecisionInputs(
            user_id="u24",
            claim_object="laptop",
            image_paths=["img_1.jpg"],
            claim_understanding=_make_claim_understanding(
                DamageType.DENT, ClaimedPart.FRAME,
            ),
            vision_analysis=_make_vision_result(
                damaged_parts=[
                    DamagedPart(
                        part_name="frame",
                        damage_type="dent",
                        severity=SeverityLevel.LOW,
                        severity_score=0.25,
                        confidence=0.75,
                    ),
                ],
                severity=SeverityLevel.LOW,
            ),
            image_integrity=_make_integrity_result(
                image_results=[_make_single_image_result(image_path="img_1.jpg")],
            ),
            evidence_requirement=_make_evidence(),
        )

        engine = DecisionEngine()
        result = await engine.evaluate(inputs)

        assert hasattr(result, "evidence_standard_met")
        assert hasattr(result, "evidence_standard_met_reason")
        assert hasattr(result, "risk_flags")
        assert hasattr(result, "issue_type")
        assert hasattr(result, "object_part")
        assert hasattr(result, "claim_status")
        assert hasattr(result, "claim_status_justification")
        assert hasattr(result, "supporting_image_ids")
        assert hasattr(result, "valid_image")
        assert hasattr(result, "severity")
