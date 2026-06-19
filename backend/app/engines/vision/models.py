"""Domain models for the vision analysis engine."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SeverityLevel(StrEnum):
    """Ordinal severity buckets returned by the vision engine."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box normalised to [0, 1]."""

    x_min: float = Field(ge=0.0, le=1.0, default=0.0)
    y_min: float = Field(ge=0.0, le=1.0, default=0.0)
    x_max: float = Field(ge=0.0, le=1.0, default=0.0)
    y_max: float = Field(ge=0.0, le=1.0, default=0.0)


class DetectedObject(BaseModel):
    """A single object detected in the image."""

    label: str = Field(default="", description="Object class label.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    bounding_box: BoundingBox | None = None


class DetectedDamage(BaseModel):
    """Visible damage located in the image."""

    damage_type: str = Field(default="", description="Category of damage (crack, scratch …).")
    description: str = Field(default="", description="Free-text description of the damage.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    bounding_box: BoundingBox | None = None


class DamagedPart(BaseModel):
    """A specific object part identified as damaged."""

    part_name: str = Field(default="", description="Canonical part label (screen, camera …).")
    damage_type: str = Field(default="", description="Damage category affecting this part.")
    severity: SeverityLevel = SeverityLevel.NONE
    severity_score: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="Continuous severity score (0 = none, 1 = critical).",
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class VisionAnalysisResult(BaseModel):
    """Aggregated output produced by the vision analysis engine.

    Contains object detection, damage localisation, part identification,
    severity estimation, and references to the source images analysed.
    """

    detected_objects: list[DetectedObject] = Field(default_factory=list)
    detected_damage: list[DetectedDamage] = Field(default_factory=list)
    damaged_parts: list[DamagedPart] = Field(default_factory=list)

    overall_severity: SeverityLevel = SeverityLevel.NONE
    overall_severity_score: float = Field(ge=0.0, le=1.0, default=0.0)

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="Overall confidence across all vision sub-tasks.",
    )

    supporting_image_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of images that support the analysis.",
    )

    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Freeform key-value pairs for additional context.",
    )
