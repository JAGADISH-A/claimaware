"""Decision engine input and output models.

Defines the structured data contracts for consuming engine outputs and
producing competition-compliant decision records.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from app.engines.claim_understanding.models import ClaimUnderstandingResult
from app.engines.evidence.models import EvidenceRequirementResult
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult


class ClaimVerdict(StrEnum):
    """Deterministic verdict categories produced by the decision engine."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"


class DecisionInputs(BaseModel):
    """All structured outputs consumed by the decision engine.

    Every field corresponds to a completed engine output.  The engine
    reads these deterministically — no LLM calls, no file I/O.
    """

    user_id: str = Field(default="")
    claim_object: str = Field(default="")
    claim_text: str = Field(default="")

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
    image_paths: list[str] = Field(default_factory=list)


class DecisionOutputs(BaseModel):
    """Complete competition output record produced by the decision engine.

    Maps directly to the output.csv schema with no extra fields.
    """

    evidence_standard_met: str = Field(default="false")
    evidence_standard_met_reason: str = Field(default="")
    risk_flags: str = Field(default="none")
    issue_type: str = Field(default="")
    object_part: str = Field(default="")
    claim_status: str = Field(default="not_enough_information")
    claim_status_justification: str = Field(default="")
    supporting_image_ids: str = Field(default="")
    valid_image: str = Field(default="true")
    severity: str = Field(default="unknown")
