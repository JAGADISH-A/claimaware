"""Placeholder verification service implementation."""

from uuid import UUID

from app.models.claim import Claim, VerificationResult
from app.services.interfaces.verification_service import IVerificationService


class VerificationService(IVerificationService):
    """Placeholder verification service — delegates to orchestrator."""

    def __init__(self, orchestrator: "IVerificationOrchestrator") -> None:  # noqa: F821
        self._orchestrator = orchestrator

    async def verify_claim(self, claim_id: UUID) -> VerificationResult:
        raise NotImplementedError("Business logic not implemented")

    async def get_verification_status(self, claim_id: UUID) -> Claim | None:
        raise NotImplementedError("Business logic not implemented")
