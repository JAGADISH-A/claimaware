"""Verification orchestrator interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.claim import Claim
from app.models.pipeline import ClaimDecision, PipelineState


class IVerificationOrchestrator(ABC):
    """Contract for coordinating the multi-stage verification pipeline."""

    @abstractmethod
    async def execute(self, claim: Claim) -> ClaimDecision:
        """Execute the full verification pipeline for a claim."""
        ...

    @abstractmethod
    async def cancel(self, claim_id: UUID) -> bool:
        """Cancel an in-progress verification."""
        ...

    @abstractmethod
    async def get_pipeline_state(self, claim_id: UUID) -> PipelineState | None:
        """Retrieve pipeline state for a claim."""
        ...
