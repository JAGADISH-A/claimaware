"""Claim processing orchestrator interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.claim import Claim
from app.models.pipeline import ClaimDecision, PipelineState


class IClaimProcessingOrchestrator(ABC):
    """Contract for coordinating the claim processing pipeline."""

    @abstractmethod
    async def process(self, claim: Claim) -> ClaimDecision:
        """Execute the full processing pipeline for a claim."""
        ...

    @abstractmethod
    async def get_state(self, claim_id: UUID) -> PipelineState | None:
        """Retrieve persisted pipeline state for a claim."""
        ...

    @abstractmethod
    async def cancel(self, claim_id: UUID) -> bool:
        """Request cancellation of an in-progress pipeline."""
        ...
