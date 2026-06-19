"""Dataset loader service interface."""

from abc import ABC, abstractmethod

from app.models.datasets.load_result import DatasetBundle, DatasetLoadResult
from app.models.datasets.records import (
    ClaimRecord,
    EvidenceRequirementRecord,
    OutputRecord,
    SampleClaimRecord,
    UserHistoryRecord,
)


class IDatasetLoaderService(ABC):
    """Contract for loading competition CSV datasets into typed models.

    All five datasets are required: claims, sample_claims, output,
    user_history, and evidence_requirements.
    """

    @abstractmethod
    def load_claims(self) -> DatasetLoadResult[ClaimRecord]:
        """Load the claims dataset."""
        ...

    @abstractmethod
    def load_sample_claims(self) -> DatasetLoadResult[SampleClaimRecord]:
        """Load the sample claims dataset."""
        ...

    @abstractmethod
    def load_output(self) -> DatasetLoadResult[OutputRecord]:
        """Load the output / submission-template dataset."""
        ...

    @abstractmethod
    def load_user_history(self) -> DatasetLoadResult[UserHistoryRecord]:
        """Load the user history dataset."""
        ...

    @abstractmethod
    def load_evidence_requirements(self) -> DatasetLoadResult[EvidenceRequirementRecord]:
        """Load the evidence requirements dataset."""
        ...

    @abstractmethod
    def load_all(self) -> DatasetBundle:
        """Load all required competition datasets."""
        ...
