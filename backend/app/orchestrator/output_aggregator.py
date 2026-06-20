"""Structural output aggregation — no business rules."""

from app.models.claim import Claim
from app.models.pipeline import (
    ClaimDecision,
    ClaimDecisionStatus,
    EngineOutputs,
    PipelineContext,
    PipelineStageStatus,
    PipelineState,
)
from app.orchestrator.interfaces.output_aggregator import IOutputAggregator


class OutputAggregator(IOutputAggregator):
    """Combine pipeline artifacts into a final decision envelope."""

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
        pipeline_success = pipeline_state.status == PipelineStageStatus.COMPLETED and error is None

        if from_cache:
            status = ClaimDecisionStatus.CACHED
        elif pipeline_state.cancelled:
            status = ClaimDecisionStatus.CANCELLED
        elif pipeline_success:
            status = ClaimDecisionStatus.COMPLETED
        else:
            status = ClaimDecisionStatus.FAILED

        engine_outputs = EngineOutputs(
            claim_understanding=context.claim_understanding,
            vision_analysis=context.vision_analysis,
            image_integrity=context.image_integrity,
            evidence_requirement=context.evidence_requirement,
            user_history=context.user_history,
            decision=context.decision,
            verification=context.verification_result,
        )

        return ClaimDecision(
            claim_id=claim.id,
            status=status,
            success=pipeline_success,
            verification=context.verification_result,
            engine_outputs=engine_outputs,
            pipeline_state=pipeline_state,
            execution_time_ms=execution_time_ms,
            from_cache=from_cache,
            error=error,
        )
