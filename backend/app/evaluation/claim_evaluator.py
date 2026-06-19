"""Placeholder claim evaluator using Pandas for analytics."""

from app.evaluation.interfaces.claim_evaluator import IClaimEvaluator
from app.models.claim import Claim, DamageAssessment, VerificationResult


class ClaimEvaluator(IClaimEvaluator):
    """Pandas-backed placeholder evaluator."""

    async def evaluate(
        self,
        claim: Claim,
        assessments: list[DamageAssessment],
    ) -> VerificationResult:
        raise NotImplementedError("Business logic not implemented")

    async def compute_confidence(self, assessments: list[DamageAssessment]) -> float:
        raise NotImplementedError("Business logic not implemented")
