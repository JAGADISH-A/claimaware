"""Pipeline state persistence interface."""

from abc import ABC, abstractmethod
from uuid import UUID

from app.models.pipeline import PipelineState


class IPipelineStateManager(ABC):
    """Contract for persisting and retrieving pipeline execution state."""

    @abstractmethod
    async def create(self, claim_id: UUID) -> PipelineState:
        """Initialize pipeline state for a claim."""
        ...

    @abstractmethod
    async def save(self, state: PipelineState) -> None:
        """Persist pipeline state."""
        ...

    @abstractmethod
    async def load(self, claim_id: UUID) -> PipelineState | None:
        """Load pipeline state for a claim."""
        ...

    @abstractmethod
    async def mark_cancelled(self, claim_id: UUID) -> None:
        """Mark a pipeline as cancelled."""
        ...

    @abstractmethod
    async def is_cancelled(self, claim_id: UUID) -> bool:
        """Check whether cancellation was requested."""
        ...
