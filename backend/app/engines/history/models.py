"""Domain models for the user history engine."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class HistoryRiskFlag(StrEnum):
    """Contextual risk indicators derived from user history.

    These flags never override image-based evidence.  They provide
    supplementary context for human reviewers and downstream scoring.
    """

    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    NO_HISTORY = "no_history"


class UserProfile(BaseModel):
    """Snapshot of the user's history record."""

    user_id: str = ""
    past_claim_count: int = Field(ge=0, default=0)
    accept_claim: int = Field(ge=0, default=0)
    manual_review_claim: int = Field(ge=0, default=0)
    rejected_claim: int = Field(ge=0, default=0)
    last_90_days_claim_count: int = Field(ge=0, default=0)
    history_flags: str = "none"
    history_summary: str = ""


class UserHistoryResult(BaseModel):
    """Structured output produced by the user history engine.

    Provides contextual risk flags and a convenience flag for manual
    review.  The engine explicitly does NOT make fraud determinations
    or override any image-based evidence.
    """

    user_id: str = ""
    profile_found: bool = False

    user_history_risk: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="Aggregate risk score from history signals (0 = low, 1 = high).",
    )
    risk_flags: list[HistoryRiskFlag] = Field(
        default_factory=list,
        description="Contextual risk indicators derived from the user's history.",
    )
    manual_review_required: bool = Field(
        default=False,
        description="Convenience flag — True when any risk flag is present.",
    )

    profile: UserProfile | None = Field(
        default=None,
        description="The matched user history record, if found.",
    )

    summary: str = Field(
        default="",
        description="Human-readable summary of the history assessment.",
    )

    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Freeform key-value pairs for additional context.",
    )
