"""Unit tests for structural output aggregation."""

from app.models.claim import Claim, VerificationResult
from app.models.pipeline import (
    PipelineContext,
    PipelineStageName,
    PipelineStageStatus,
    PipelineState,
    StageExecutionRecord,
)
from app.orchestrator.output_aggregator import OutputAggregator


def test_output_aggregator_does_not_apply_business_rules():
    claim = Claim(policy_number="POL-1", claimant_name="User")
    context = PipelineContext(
        claim=claim,
        verification_result=VerificationResult(is_valid=False, confidence=0.1, flags=["x"]),
    )
    state = PipelineState(
        claim_id=claim.id,
        status=PipelineStageStatus.COMPLETED,
        stages=[StageExecutionRecord(stage=PipelineStageName.EVALUATE_CLAIM, status=PipelineStageStatus.COMPLETED)],
    )

    decision = OutputAggregator().aggregate(
        claim=claim,
        context=context,
        pipeline_state=state,
        execution_time_ms=12.5,
    )

    assert decision.verification is not None
    assert decision.verification.is_valid is False
    assert decision.success is True
