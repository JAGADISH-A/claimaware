"""Domain models for the evidence requirement engine."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class EvidenceStandard(StrEnum):
    """Whether the submitted evidence meets the required standard."""

    MET = "met"
    NOT_MET = "not_met"
    PARTIALLY_MET = "partially_met"
    NO_REQUIREMENT_FOUND = "no_requirement_found"


class EvidenceRequirementResult(BaseModel):
    """Structured output produced by the evidence requirement engine.

    Matches the competition's evidence_requirements.csv schema:
    requirement_id, claim_object, applies_to, minimum_image_evidence.
    """

    requirement_id: str = Field(default="")
    claim_object: str = Field(default="")
    applies_to: str = Field(default="")
    minimum_image_evidence: str = Field(default="")

    evidence_standard_met: EvidenceStandard = EvidenceStandard.NO_REQUIREMENT_FOUND
    evidence_standard_met_reason: str = Field(default="")

    metadata: dict[str, str] = Field(default_factory=dict)
