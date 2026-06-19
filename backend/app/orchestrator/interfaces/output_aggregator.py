"""Output aggregation interface."""

from abc import ABC, abstractmethod

from app.models.claim import Claim
from app.models.pipeline import ClaimDecision, PipelineContext, PipelineState


class IOutputAggregator(ABC):
    """Contract for structurally combining pipeline outputs into a decision envelope."""

    @abstractmethod
    def aggregate(
        self,
        claim: Claim,
        context: PipelineContext,
        pipeline_state: PipelineState,
        execution_time_ms: float,
        *,
        from_cache: bool = False,
        error: str | None = None,
    ) -> ClaimDecision:
        """Combine pipeline outputs without applying business rules."""
        ...
