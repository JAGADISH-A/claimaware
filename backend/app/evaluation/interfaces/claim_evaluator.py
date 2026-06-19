"""Claim evaluator interface."""

from abc import ABC, abstractmethod

from app.models.claim import Claim, DamageAssessment, VerificationResult


class IClaimEvaluator(ABC):
    """Contract for aggregating engine outputs into verification decisions."""

    @abstractmethod
    async def evaluate(
        self,
        claim: Claim,
        assessments: list[DamageAssessment],
    ) -> VerificationResult:
        """Evaluate damage assessments and produce a verification result."""
        ...

    @abstractmethod
    async def compute_confidence(self, assessments: list[DamageAssessment]) -> float:
        """Compute aggregate confidence score from assessments."""
        ...
