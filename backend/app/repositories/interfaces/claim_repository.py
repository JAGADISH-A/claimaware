"""Claim repository interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.claim import Claim


class IClaimRepository(ABC):
    """Contract for claim persistence operations."""

    @abstractmethod
    async def save(self, claim: Claim) -> Claim:
        """Persist a claim entity."""
        ...

    @abstractmethod
    async def find_by_id(self, claim_id: UUID) -> Claim | None:
        """Find a claim by its identifier."""
        ...

    @abstractmethod
    async def find_all(self, limit: int = 50, offset: int = 0) -> list[Claim]:
        """Retrieve paginated claims."""
        ...

    @abstractmethod
    async def delete(self, claim_id: UUID) -> bool:
        """Delete a claim by identifier."""
        ...
