"""Claim understanding engine interface."""

from abc import ABC, abstractmethod

from app.engines.claim_understanding.models import ClaimUnderstandingResult


class IClaimUnderstandingEngine(ABC):
    """Contract for extracting structured meaning from user claim text."""

    @abstractmethod
    async def understand(self, user_claim: str) -> ClaimUnderstandingResult:
        """Parse a raw claim string into a structured understanding.

        Extracts damage type, claimed object part, normalises the
        claim language, and returns a confidence score.
        """
        ...

    @abstractmethod
    async def understand_batch(self, user_claims: list[str]) -> list[ClaimUnderstandingResult]:
        """Parse multiple claim strings in a single call."""
        ...
