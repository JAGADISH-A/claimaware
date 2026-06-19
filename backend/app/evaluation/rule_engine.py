"""Deterministic rule evaluation for claim decisions.

All decision logic is expressed as pure functions that inspect
structured engine outputs.  No LLM calls, no file I/O, no external
dependencies beyond the engine result models.
"""

from __future__ import annotations

from app.engines.claim_understanding.models import ClaimUnderstandingResult, ClaimedPart
from app.engines.evidence.models import EvidenceRequirementResult, EvidenceStandard
from app.engines.history.models import HistoryRiskFlag, UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult, RiskIndicator
from app.engines.vision.models import SeverityLevel, VisionAnalysisResult

# ---------------------------------------------------------------------------
# Evidence standard evaluation
# ---------------------------------------------------------------------------

EVIDENCE_STANDARD_MAP: dict[EvidenceStandard, tuple[str, str]] = {
    EvidenceStandard.MET: ("true", "Evidence standard met."),
    EvidenceStandard.PARTIALLY_MET: (
        "partial",
        "Some evidence submitted but does not fully meet the standard.",
    ),
    EvidenceStandard.NOT_MET: ("false", "Submitted evidence does not meet the standard."),
    EvidenceStandard.NO_REQUIREMENT_FOUND: (
        "false",
        "No matching evidence requirement found for this claim type.",
    ),
}


def evaluate_evidence_standard(
    evidence: EvidenceRequirementResult,
    image_count: int,
    has_valid_images: bool,
) -> tuple[str, str]:
    """Determine evidence_standard_met and reason.

    Returns a (value, reason) pair ready for the output record.
    The engine's own reason is preferred when available.
    """
    if not has_valid_images and image_count > 0:
        return "false", "Submitted images failed integrity validation."

    value, default_reason = EVIDENCE_STANDARD_MAP.get(
        evidence.evidence_standard_met,
        ("false", "Unable to evaluate evidence standard."),
    )
    reason = evidence.evidence_standard_met_reason or default_reason
    return value, reason


# ---------------------------------------------------------------------------
# Image quality assessment
# ---------------------------------------------------------------------------


def evaluate_image_validity(
    integrity: ImageIntegrityResult,
) -> tuple[bool, list[str]]:
    """Assess whether images are valid for verification.

    Returns (is_valid, list of quality-related risk flag strings).
    """
    if not integrity.image_results:
        return False, []

    quality_flags: list[str] = []

    for result in integrity.image_results:
        if result.quality.is_blurry:
            quality_flags.append(RiskIndicator.BLURRY_IMAGE.value)
        if result.quality.is_low_light or result.quality.has_glare:
            quality_flags.append(RiskIndicator.LOW_LIGHT_OR_GLARE.value)
        if any(
            ind in result.risk_indicators
            for ind in (
                RiskIndicator.CROPPED_OR_OBSTRUCTED,
                RiskIndicator.WRONG_OBJECT,
                RiskIndicator.WRONG_OBJECT_PART,
            )
        ):
            quality_flags.append(RiskIndicator.CROPPED_OR_OBSTRUCTED.value)

    all_blurry = all(r.quality.is_blurry for r in integrity.image_results)
    has_wrong_object = any(
        RiskIndicator.WRONG_OBJECT in r.risk_indicators
        for r in integrity.image_results
    )

    is_valid = not all_blurry and not has_wrong_object and len(integrity.image_results) > 0
    return is_valid, quality_flags


# ---------------------------------------------------------------------------
# Object and damage matching
# ---------------------------------------------------------------------------


def evaluate_object_match(
    claim_understanding: ClaimUnderstandingResult,
    vision: VisionAnalysisResult,
) -> tuple[bool, str]:
    """Check whether the claimed object part matches detected parts.

    When claimed_part is OTHER, any detected part is considered a match
    since the claim is not specific about which part is affected.

    Returns (matches, description).
    """
    claimed_part = claim_understanding.claimed_part.value
    detected_part_names = [dp.part_name.lower() for dp in vision.damaged_parts]
    detected_labels = [obj.label.lower() for obj in vision.detected_objects]

    if not detected_part_names and not detected_labels:
        return False, "No object or part detected in images."

    if claimed_part == ClaimedPart.OTHER.value:
        if detected_part_names or detected_labels:
            return True, "Claim is non-specific about the part; visual evidence available."

    part_match = any(claimed_part in dp for dp in detected_part_names)
    label_match = any(claimed_part in lbl for lbl in detected_labels)

    if part_match or label_match:
        return True, f"Claimed part '{claimed_part}' matches visual evidence."

    return False, f"Claimed part '{claimed_part}' not found in detected evidence."


def evaluate_damage_match(
    claim_understanding: ClaimUnderstandingResult,
    vision: VisionAnalysisResult,
) -> tuple[bool, str]:
    """Check whether the claimed damage type matches detected damage.

    When damage_type is OTHER, any detected damage is considered a match
    since the claim is not specific about the damage type.

    Returns (matches, description).
    """
    claimed_damage = claim_understanding.damage_type.value

    if not vision.damaged_parts and not vision.detected_damage:
        return False, "No damage detected in images."

    detected_damage_types = [dp.damage_type.lower() for dp in vision.damaged_parts]
    detected_damage_labels = [dd.damage_type.lower() for dd in vision.detected_damage]

    all_detected = set(detected_damage_types + detected_damage_labels)

    if claimed_damage == "other" and all_detected:
        return True, "Claim is non-specific about damage type; visual damage confirmed."

    if claimed_damage in all_detected:
        return True, f"Claimed damage '{claimed_damage}' confirmed by visual evidence."

    if not all_detected:
        return False, "No damage type detected to compare against claim."

    return False, (
        f"Claimed damage '{claimed_damage}' not confirmed; "
        f"detected: {', '.join(sorted(all_detected))}."
    )


# ---------------------------------------------------------------------------
# Supporting image selection
# ---------------------------------------------------------------------------


def select_supporting_images(
    vision: VisionAnalysisResult,
    integrity: ImageIntegrityResult,
    image_paths: list[str],
) -> list[str]:
    """Select images that support the claim decision.

    Prefers vision-engine-reported supporting images, falls back to
    all images that passed integrity checks.
    """
    if vision.supporting_image_ids:
        return vision.supporting_image_ids

    valid_images = [
        r.image_path
        for r in integrity.image_results
        if not r.quality.is_blurry
        and RiskIndicator.WRONG_OBJECT not in r.risk_indicators
    ]
    if valid_images:
        return valid_images

    return image_paths


# ---------------------------------------------------------------------------
# Risk flag aggregation
# ---------------------------------------------------------------------------


def aggregate_risk_flags(
    integrity: ImageIntegrityResult,
    user_history: UserHistoryResult,
    image_quality_flags: list[str],
) -> list[str]:
    """Merge all risk flags from integrity, history, and quality checks.

    Returns a deduplicated, sorted list of competition-approved risk
    flag strings.
    """
    flags: set[str] = set()

    for indicator in integrity.all_risk_indicators:
        flags.add(indicator.value)

    for flag in image_quality_flags:
        flags.add(flag)

    for hflag in user_history.risk_flags:
        if hflag in (HistoryRiskFlag.USER_HISTORY_RISK, HistoryRiskFlag.MANUAL_REVIEW_REQUIRED):
            flags.add(hflag.value)

    flags.discard(RiskIndicator.MANUAL_REVIEW_REQUIRED.value)
    if integrity.requires_manual_review or user_history.manual_review_required:
        flags.add(RiskIndicator.MANUAL_REVIEW_REQUIRED.value)

    return sorted(flags)


# ---------------------------------------------------------------------------
# Verdict determination
# ---------------------------------------------------------------------------


def determine_verdict(
    object_matches: bool,
    damage_matches: bool,
    damage_absent: bool,
    has_valid_images: bool,
    evidence_standard_met: str,
    has_detected_objects: bool = False,
) -> tuple[str, str]:
    """Apply the decision rules to produce a verdict and justification.

    Rules are evaluated in priority order:
    1. supported — all checks pass
    2. not_enough_information — images exist but cannot verify
    3. contradicted — clear visual evidence contradicts the claim

    Returns (claim_status, claim_status_justification).
    """
    if not has_valid_images:
        return (
            "not_enough_information",
            "Image quality or integrity prevents verification.",
        )

    if evidence_standard_met == "false":
        return (
            "not_enough_information",
            "Submitted evidence does not meet the required standard.",
        )

    if has_valid_images and object_matches and damage_matches:
        return (
            "supported",
            "Claimed damage matches detected damage on the claimed part.",
        )

    if has_valid_images and object_matches and damage_absent:
        return (
            "contradicted",
            "The claimed part is visible but no matching damage was detected.",
        )

    if has_valid_images and object_matches and not damage_matches and not damage_absent:
        return (
            "contradicted",
            "The claimed damage type does not match the visible damage.",
        )

    if has_valid_images and not object_matches:
        if has_detected_objects:
            return (
                "contradicted",
                "The claimed object or part is not visible in the submitted images.",
            )
        return (
            "not_enough_information",
            "The claimed object or part is not visible in the submitted images.",
        )

    return (
        "not_enough_information",
        "Insufficient evidence to determine claim status.",
    )


# ---------------------------------------------------------------------------
# Severity mapping
# ---------------------------------------------------------------------------

_SEVERITY_MAP: dict[SeverityLevel, str] = {
    SeverityLevel.NONE: "none",
    SeverityLevel.LOW: "low",
    SeverityLevel.MEDIUM: "medium",
    SeverityLevel.HIGH: "high",
    SeverityLevel.CRITICAL: "high",
}


def map_severity(vision: VisionAnalysisResult) -> str:
    """Map the vision engine's severity level to the competition string."""
    return _SEVERITY_MAP.get(vision.overall_severity, "unknown")
