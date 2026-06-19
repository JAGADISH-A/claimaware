"""Placeholder claim repository implementation."""

from uuid import UUID

from app.models.claim import Claim
from app.repositories.interfaces.claim_repository import IClaimRepository


class InMemoryClaimRepository(IClaimRepository):
    """In-memory placeholder repository for development."""

    def __init__(self) -> None:
        self._store: dict[UUID, Claim] = {}

    async def save(self, claim: Claim) -> Claim:
        raise NotImplementedError("Business logic not implemented")

    async def find_by_id(self, claim_id: UUID) -> Claim | None:
        raise NotImplementedError("Business logic not implemented")

    async def find_all(self, limit: int = 50, offset: int = 0) -> list[Claim]:
        raise NotImplementedError("Business logic not implemented")

    async def delete(self, claim_id: UUID) -> bool:
        raise NotImplementedError("Business logic not implemented")
