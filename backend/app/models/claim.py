"""Domain entity models."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ClaimStatus(StrEnum):
    """Lifecycle states for a damage claim."""

    PENDING = "pending"
    PROCESSING = "processing"
    VERIFIED = "verified"
    REJECTED = "rejected"
    REQUIRES_REVIEW = "requires_review"


class DamageAssessment(BaseModel):
    """Placeholder domain model for damage assessment results."""

    severity_score: float = Field(ge=0.0, le=1.0, default=0.0)
    damage_type: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    metadata: dict[str, str] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Placeholder domain model for claim verification outcome."""

    is_valid: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    flags: list[str] = Field(default_factory=list)
    assessment: DamageAssessment | None = None


class Claim(BaseModel):
    """Core domain entity representing a damage claim."""

    id: UUID = Field(default_factory=uuid4)
    policy_number: str
    claimant_name: str
    status: ClaimStatus = ClaimStatus.PENDING
    image_paths: list[str] = Field(default_factory=list)
    verification: VerificationResult | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
