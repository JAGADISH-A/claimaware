"""API schema definitions for claim operations."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.claim import ClaimStatus, VerificationResult


class ClaimCreateRequest(BaseModel):
    """Request schema for creating a new claim."""

    policy_number: str = Field(..., min_length=1, max_length=64)
    claimant_name: str = Field(..., min_length=1, max_length=256)


class ClaimVerificationRequest(BaseModel):
    """Request schema for initiating claim verification."""

    claim_id: UUID


class ClaimResponse(BaseModel):
    """Response schema for claim data."""

    id: UUID
    policy_number: str
    claimant_name: str
    status: ClaimStatus
    image_paths: list[str]
    verification: VerificationResult | None
    created_at: datetime
    updated_at: datetime


class ClaimVerificationResponse(BaseModel):
    """Response schema for verification results."""

    claim_id: UUID
    status: ClaimStatus
    verification: VerificationResult | None


class ClaimStatusResponse(BaseModel):
    """Response schema for claim status lookup."""

    claim_id: UUID
    status: ClaimStatus
    updated_at: datetime
