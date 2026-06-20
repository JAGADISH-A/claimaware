"""Pipeline execution and claim decision models."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from app.evaluation.models import DecisionOutputs
from app.engines.claim_understanding.models import ClaimUnderstandingResult
from app.engines.evidence.models import EvidenceRequirementResult
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult
from app.models.claim import Claim, VerificationResult


class PipelineStageName(StrEnum):
    """Ordered pipeline stages executed by the orchestrator."""

    UNDERSTAND_CLAIM = "understand_claim"
    ANALYZE_VISION = "analyze_vision"
    CHECK_INTEGRITY = "check_integrity"
    CHECK_EVIDENCE = "check_evidence"
    CHECK_HISTORY = "check_history"
    DECIDE = "decide"


class PipelineStageStatus(StrEnum):
    """Status of an individual pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ClaimDecisionStatus(StrEnum):
    """Overall outcome status for a processed claim."""

    COMPLETED = "completed"
    FAILED = "failed"
    CACHED = "cached"
    CANCELLED = "cancelled"


class StageExecutionRecord(BaseModel):
    """Execution metadata for a single pipeline stage."""

    stage: PipelineStageName
    status: PipelineStageStatus = PipelineStageStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: float | None = None
    attempt_count: int = 0
    error: str | None = None


class PipelineState(BaseModel):
    """Persisted pipeline execution state."""

    claim_id: UUID
    status: PipelineStageStatus = PipelineStageStatus.PENDING
    current_stage: PipelineStageName | None = None
    stages: list[StageExecutionRecord] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    cancelled: bool = False


class EngineOutputs(BaseModel):
    """Collected outputs from all production pipeline engines."""

    claim_understanding: ClaimUnderstandingResult = Field(
        default_factory=ClaimUnderstandingResult,
    )
    vision_analysis: VisionAnalysisResult = Field(
        default_factory=VisionAnalysisResult,
    )
    image_integrity: ImageIntegrityResult = Field(
        default_factory=ImageIntegrityResult,
    )
    evidence_requirement: EvidenceRequirementResult = Field(
        default_factory=EvidenceRequirementResult,
    )
    user_history: UserHistoryResult = Field(
        default_factory=UserHistoryResult,
    )
    decision: DecisionOutputs | None = None
    verification: VerificationResult | None = None


class PipelineContext(BaseModel):
    """Mutable context passed sequentially through pipeline stages."""

    claim: Claim
    claim_object: str = ""
    claim_understanding: ClaimUnderstandingResult = Field(
        default_factory=ClaimUnderstandingResult,
    )
    vision_analysis: VisionAnalysisResult = Field(
        default_factory=VisionAnalysisResult,
    )
    image_integrity: ImageIntegrityResult = Field(
        default_factory=ImageIntegrityResult,
    )
    evidence_requirement: EvidenceRequirementResult = Field(
        default_factory=EvidenceRequirementResult,
    )
    user_history: UserHistoryResult = Field(
        default_factory=UserHistoryResult,
    )
    decision: DecisionOutputs | None = None
    verification_result: VerificationResult | None = None

    @property
    def claim_id(self) -> UUID:
        return self.claim.id


class ClaimDecision(BaseModel):
    """Final aggregated result returned by the processing orchestrator."""

    claim_id: UUID
    status: ClaimDecisionStatus
    success: bool
    verification: VerificationResult | None = None
    engine_outputs: EngineOutputs = Field(default_factory=EngineOutputs)
    pipeline_state: PipelineState
    execution_time_ms: float
    from_cache: bool = False
    error: str | None = None
