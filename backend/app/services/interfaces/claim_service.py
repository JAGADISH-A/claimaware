"""Claim service interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.claim import Claim
from app.schemas.claim import ClaimCreateRequest


class IClaimService(ABC):
    """Contract for claim lifecycle management."""

    @abstractmethod
    async def create_claim(self, request: ClaimCreateRequest) -> Claim:
        """Create a new damage claim."""
        ...

    @abstractmethod
    async def get_claim(self, claim_id: UUID) -> Claim | None:
        """Retrieve a claim by identifier."""
        ...

    @abstractmethod
    async def list_claims(self, limit: int = 50, offset: int = 0) -> list[Claim]:
        """List claims with pagination."""
        ...
