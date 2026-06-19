"""Verification service interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.claim import Claim, VerificationResult


class IVerificationService(ABC):
    """Contract for AI-powered claim verification."""

    @abstractmethod
    async def verify_claim(self, claim_id: UUID) -> VerificationResult:
        """Run verification pipeline for a claim."""
        ...

    @abstractmethod
    async def get_verification_status(self, claim_id: UUID) -> Claim | None:
        """Get current verification status for a claim."""
        ...
