"""Domain models for the image integrity engine."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RiskIndicator(StrEnum):
    """Risk flags the engine may emit.

    The engine NEVER declares fraud.  It only surfaces these indicators
    for downstream human or automated review.  Values are restricted to
    the competition-approved set.
    """

    BLURRY_IMAGE = "blurry_image"
    CROPPED_OR_OBSTRUCTED = "cropped_or_obstructed"
    LOW_LIGHT_OR_GLARE = "low_light_or_glare"
    WRONG_OBJECT = "wrong_object"
    WRONG_OBJECT_PART = "wrong_object_part"
    DAMAGE_NOT_VISIBLE = "damage_not_visible"
    POSSIBLE_MANIPULATION = "possible_manipulation"
    NON_ORIGINAL_IMAGE = "non_original_image"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"


class ImageQualityMetrics(BaseModel):
    """Raw numeric metrics computed from the image pixels."""

    blur_score: float = Field(
        ge=0.0,
        default=0.0,
        description="Laplacian variance (higher = sharper).",
    )
    brightness: float = Field(
        ge=0.0,
        le=255.0,
        default=0.0,
        description="Mean luminance (0 = black, 255 = white).",
    )
    glare_ratio: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="Fraction of pixels above the glare threshold.",
    )


class ImageQualityResult(BaseModel):
    """Output of the image quality sub-module for a single image."""

    image_path: str = ""
    metrics: ImageQualityMetrics = Field(default_factory=ImageQualityMetrics)
    is_blurry: bool = False
    is_low_light: bool = False
    has_glare: bool = False
    quality_risk_indicators: list[RiskIndicator] = Field(default_factory=list)


class ObjectValidationResult(BaseModel):
    """Output of the object validation sub-module for a single image."""

    image_path: str = ""
    detected_object_label: str = ""
    object_matches_claim: bool = True
    claimed_part_visible: bool = True
    object_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    validation_risk_indicators: list[RiskIndicator] = Field(default_factory=list)


class ExifInspectionResult(BaseModel):
    """Output of the EXIF metadata inspection for a single image."""

    image_path: str = ""
    has_exif: bool = False
    original_timestamp: str | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    gps_present: bool = False
    suspected_screenshot: bool = False
    exif_risk_indicators: list[RiskIndicator] = Field(default_factory=list)


class DuplicateCheckResult(BaseModel):
    """Output of the perceptual-hash duplicate check for a set of images."""

    hash_algorithm: str = "average"
    image_hashes: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of image path to hex perceptual hash.",
    )
    duplicate_groups: list[list[str]] = Field(
        default_factory=list,
        description="Groups of images deemed perceptually identical.",
    )
    duplicate_risk_indicators: list[RiskIndicator] = Field(default_factory=list)


class ManipulationRiskResult(BaseModel):
    """Optional output from a pluggable manipulation-detection provider."""

    image_path: str = ""
    risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    risk_indicators: list[RiskIndicator] = Field(default_factory=list)
    explanation: str = ""


class ImageIntegrityResult(BaseModel):
    """Aggregated output produced by the image integrity engine.

    Combines quality, validation, integrity, and optional manipulation
    sub-results for every image in the claim, plus a deduplicated
    master list of risk indicators.
    """

    image_results: list[SingleImageIntegrityResult] = Field(default_factory=list)
    duplicate_check: DuplicateCheckResult = Field(default_factory=DuplicateCheckResult)

    all_risk_indicators: list[RiskIndicator] = Field(
        default_factory=list,
        description="Deduplicated union of every indicator across all sub-modules.",
    )
    requires_manual_review: bool = Field(
        default=False,
        description="Convenience flag — True when any risk indicator is present.",
    )
    metadata: dict[str, str] = Field(default_factory=dict)


class SingleImageIntegrityResult(BaseModel):
    """Per-image integrity result bundled into the aggregated output."""

    image_path: str = ""
    quality: ImageQualityResult = Field(default_factory=ImageQualityResult)
    object_validation: ObjectValidationResult | None = None
    exif: ExifInspectionResult = Field(default_factory=ExifInspectionResult)
    manipulation: ManipulationRiskResult | None = None
    risk_indicators: list[RiskIndicator] = Field(default_factory=list)
