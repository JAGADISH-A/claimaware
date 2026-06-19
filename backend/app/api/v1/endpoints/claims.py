"""Claim API endpoints (placeholder routes)."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.claim import (
    ClaimCreateRequest,
    ClaimResponse,
    ClaimStatusResponse,
    ClaimVerificationRequest,
    ClaimVerificationResponse,
)
from app.services.interfaces.claim_service import IClaimService
from app.services.interfaces.verification_service import IVerificationService
from app.core.dependencies import get_claim_service, get_verification_service

router = APIRouter()


@router.post("/", response_model=ClaimResponse, status_code=status.HTTP_201_CREATED)
async def create_claim(
    request: ClaimCreateRequest,
    claim_service: Annotated[IClaimService, Depends(get_claim_service)],
) -> ClaimResponse:
    """Create a new damage claim."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Claim creation not yet implemented",
    )


@router.get("/{claim_id}", response_model=ClaimResponse)
async def get_claim(
    claim_id: UUID,
    claim_service: Annotated[IClaimService, Depends(get_claim_service)],
) -> ClaimResponse:
    """Retrieve a claim by ID."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Claim retrieval not yet implemented",
    )


@router.post("/verify", response_model=ClaimVerificationResponse)
async def verify_claim(
    request: ClaimVerificationRequest,
    verification_service: Annotated[IVerificationService, Depends(get_verification_service)],
) -> ClaimVerificationResponse:
    """Initiate AI verification for a claim."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Claim verification not yet implemented",
    )


@router.get("/{claim_id}/status", response_model=ClaimStatusResponse)
async def get_claim_status(
    claim_id: UUID,
    verification_service: Annotated[IVerificationService, Depends(get_verification_service)],
) -> ClaimStatusResponse:
    """Get verification status for a claim."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Status lookup not yet implemented",
    )
