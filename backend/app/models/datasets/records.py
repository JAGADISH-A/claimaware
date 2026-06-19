"""Strongly typed row models for CSV datasets."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ClaimObject(StrEnum):
    """Object type being claimed."""

    CAR = "car"
    LAPTOP = "laptop"
    PACKAGE = "package"


class ClaimStatus(StrEnum):
    """Outcome status for a verified claim (sample_claims.csv)."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"


# ---------------------------------------------------------------------------
# Required datasets (always present)
# ---------------------------------------------------------------------------

class ClaimRecord(BaseModel):
    """Row model for claims.csv — the competition input file."""

    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1)
    image_paths: list[str] = Field(default_factory=list)
    user_claim: str = Field(default="")
    claim_object: str = Field(default="")

    @field_validator("image_paths", mode="before")
    @classmethod
    def parse_image_paths(cls, value: object) -> list[str]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [part.strip() for part in str(value).split(";") if part.strip()]


class SampleClaimRecord(BaseModel):
    """Row model for sample_claims.csv — labelled ground-truth rows."""

    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1)
    image_paths: list[str] = Field(default_factory=list)
    user_claim: str = Field(default="")
    claim_object: str = Field(default="")

    # Ground-truth labels
    evidence_standard_met: str = Field(default="")
    evidence_standard_met_reason: str = Field(default="")
    risk_flags: str = Field(default="")
    issue_type: str = Field(default="")
    object_part: str = Field(default="")
    claim_status: str = Field(default="")
    claim_status_justification: str = Field(default="")
    supporting_image_ids: str = Field(default="")
    valid_image: str = Field(default="")
    severity: str = Field(default="")

    @field_validator("image_paths", mode="before")
    @classmethod
    def parse_image_paths(cls, value: object) -> list[str]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [part.strip() for part in str(value).split(";") if part.strip()]

    @field_validator(
        "evidence_standard_met",
        "valid_image",
        mode="before",
    )
    @classmethod
    def coerce_bool_to_string(cls, value: object) -> str:
        if isinstance(value, bool):
            return str(value).lower()
        if hasattr(value, "item"):
            try:
                return str(value.item()).lower()
            except (ValueError, AttributeError):
                pass
        return str(value) if value is not None else ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_none_strings(cls, data: object) -> object:
        """Replace None values with empty strings for str fields."""
        if not isinstance(data, dict):
            return data
        return {k: ("" if v is None else v) for k, v in data.items()}


class OutputRecord(BaseModel):
    """Row model for output.csv — the submission template."""

    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(default="")
    evidence_standard_met: str = Field(default="")
    evidence_standard_met_reason: str = Field(default="")
    risk_flags: str = Field(default="")
    issue_type: str = Field(default="")
    object_part: str = Field(default="")
    claim_status: str = Field(default="")
    claim_status_justification: str = Field(default="")
    supporting_image_ids: str = Field(default="")
    valid_image: str = Field(default="")
    severity: str = Field(default="")

    @model_validator(mode="before")
    @classmethod
    def _coerce_none_strings(cls, data: object) -> object:
        """Replace None values with empty strings for str fields."""
        if not isinstance(data, dict):
            return data
        return {k: ("" if v is None else v) for k, v in data.items()}


# ---------------------------------------------------------------------------
# Required datasets (always present)
# ---------------------------------------------------------------------------

class UserHistoryRecord(BaseModel):
    """Row model for user_history.csv — competition dataset."""

    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1)
    past_claim_count: int = Field(default=0, ge=0)
    accept_claim: int = Field(default=0, ge=0)
    manual_review_claim: int = Field(default=0, ge=0)
    rejected_claim: int = Field(default=0, ge=0)
    last_90_days_claim_count: int = Field(default=0, ge=0)
    history_flags: str = Field(default="none")
    history_summary: str = Field(default="")


class EvidenceRequirementRecord(BaseModel):
    """Row model for evidence_requirements.csv — competition dataset."""

    model_config = ConfigDict(str_strip_whitespace=True)

    requirement_id: str = Field(..., min_length=1)
    claim_object: str = Field(default="")
    applies_to: str = Field(default="")
    minimum_image_evidence: str = Field(default="")
