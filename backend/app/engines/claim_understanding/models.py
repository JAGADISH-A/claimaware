"""Domain models for the claim understanding engine."""

from enum import StrEnum

from pydantic import BaseModel, Field


class DamageType(StrEnum):
    """Canonical damage categories extracted from claim text."""

    CRACK = "crack"
    SCRATCH = "scratch"
    DENT = "dent"
    WATER_DAMAGE = "water_damage"
    BURN = "burn"
    MISSING_PART = "missing_part"
    DISCOLORATION = "discoloration"
    MALFUNCTION = "malfunction"
    OTHER = "other"


class ClaimedPart(StrEnum):
    """Common object parts referenced in damage claims."""

    SCREEN = "screen"
    BACK_COVER = "back_cover"
    BATTERY = "battery"
    CAMERA = "camera"
    BUTTON = "button"
    CHARGING_PORT = "charging_port"
    SPEAKER = "speaker"
    MICROPHONE = "microphone"
    FRAME = "frame"
    LENS = "lens"
    DISPLAY = "display"
    OTHER = "other"


class ClaimUnderstandingResult(BaseModel):
    """Structured output produced by the claim understanding engine.

    Represents the system's interpretation of a free-text user claim.
    """

    damage_type: DamageType = DamageType.OTHER
    claimed_part: ClaimedPart = ClaimedPart.OTHER
    normalized_claim: str = Field(
        default="",
        description="Cleaned and standardised version of the original claim text.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="Overall confidence in the extraction (0 = no confidence, 1 = certain).",
    )
    raw_input: str = Field(
        default="",
        description="Original unmodified claim text for auditability.",
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Freeform key-value pairs for additional context.",
    )
