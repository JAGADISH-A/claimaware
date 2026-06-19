"""Generic result wrapper for dataset load operations."""

from __future__ import annotations

from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from app.models.datasets.records import (
    ClaimRecord,
    EvidenceRequirementRecord,
    OutputRecord,
    SampleClaimRecord,
    UserHistoryRecord,
)

T = TypeVar("T")


class DatasetLoadResult(BaseModel, Generic[T]):
    """Outcome of loading a single CSV dataset."""

    records: list[T] = Field(default_factory=list)
    found: bool = False
    path: Path | None = None
    skipped_rows: int = 0
    message: str | None = None

    @property
    def loaded(self) -> bool:
        """True when the source file existed and was read successfully."""
        return self.found and self.message is None

    @property
    def count(self) -> int:
        """Number of successfully parsed records."""
        return len(self.records)


class DatasetBundle(BaseModel):
    """Aggregate of all competition dataset files.

    All five files are required: claims, sample_claims, output,
    user_history, and evidence_requirements.
    """

    claims: DatasetLoadResult[ClaimRecord]
    sample_claims: DatasetLoadResult[SampleClaimRecord]
    output: DatasetLoadResult[OutputRecord]
    user_history: DatasetLoadResult[UserHistoryRecord]
    evidence_requirements: DatasetLoadResult[EvidenceRequirementRecord]

    @property
    def required_found(self) -> bool:
        """True when all five required datasets loaded."""
        return all(
            result.found
            for result in (
                self.claims,
                self.sample_claims,
                self.output,
                self.user_history,
                self.evidence_requirements,
            )
        )

    @property
    def all_found(self) -> bool:
        """True when every configured dataset file was present."""
        return self.required_found
