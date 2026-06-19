"""Evidence requirement engine interface."""

from abc import ABC, abstractmethod

from app.engines.evidence.models import EvidenceRequirementResult


class IEvidenceRequirementEngine(ABC):
    """Contract for evaluating claim evidence against dataset requirements."""

    @abstractmethod
    async def evaluate(
        self,
        claim_object: str,
        issue_type: str,
        image_paths: list[str],
        visible_parts: list[str] | None = None,
        submitted_documents: list[str] | None = None,
    ) -> EvidenceRequirementResult:
        """Evaluate submitted evidence against requirements for *claim_object*.

        Matches the claim object and issue type against the requirements
        loaded from ``evidence_requirements.csv``.
        """
        ...

    @abstractmethod
    async def get_requirement(
        self,
        claim_object: str,
        issue_type: str,
    ) -> dict[str, object] | None:
        """Return the matching requirement row, or ``None``."""
        ...
