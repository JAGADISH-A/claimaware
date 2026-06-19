"""Placeholder service implementations (no business logic)."""

from uuid import UUID

from app.models.claim import Claim
from app.schemas.claim import ClaimCreateRequest
from app.services.interfaces.claim_service import IClaimService


class ClaimService(IClaimService):
    """Placeholder claim service — delegates to repository layer."""

    def __init__(self, claim_repository: "IClaimRepository") -> None:  # noqa: F821
        self._repository = claim_repository

    async def create_claim(self, request: ClaimCreateRequest) -> Claim:
        raise NotImplementedError("Business logic not implemented")

    async def get_claim(self, claim_id: UUID) -> Claim | None:
        raise NotImplementedError("Business logic not implemented")

    async def list_claims(self, limit: int = 50, offset: int = 0) -> list[Claim]:
        raise NotImplementedError("Business logic not implemented")
