"""Pipeline execution and claim decision models."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from app.engines.interfaces.image_analysis import ImageMetadata
from app.models.claim import Claim, DamageAssessment, VerificationResult


class PipelineStageName(StrEnum):
    """Ordered pipeline stages executed by the orchestrator."""

    VALIDATE_IMAGES = "validate_images"
    PREPROCESS_IMAGES = "preprocess_images"
    EXTRACT_METADATA = "extract_metadata"
    DETECT_DAMAGE = "detect_damage"
    EVALUATE_CLAIM = "evaluate_claim"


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
    """Collected outputs from all pipeline engines."""

    validated_paths: list[str] = Field(default_factory=list)
    processed_paths: list[str] = Field(default_factory=list)
    image_metadata: list[ImageMetadata] = Field(default_factory=list)
    damage_assessments: list[DamageAssessment] = Field(default_factory=list)
    verification: VerificationResult | None = None


class PipelineContext(BaseModel):
    """Mutable context passed sequentially through pipeline stages."""

    claim: Claim
    validated_paths: list[str] = Field(default_factory=list)
    processed_paths: list[str] = Field(default_factory=list)
    image_metadata: list[ImageMetadata] = Field(default_factory=list)
    damage_assessments: list[DamageAssessment] = Field(default_factory=list)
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
