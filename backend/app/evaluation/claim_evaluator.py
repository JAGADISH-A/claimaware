"""Production claim evaluator powered by the DecisionEngine."""

from __future__ import annotations

from app.evaluation.decision_engine import DecisionEngine
from app.evaluation.interfaces.claim_evaluator import IClaimEvaluator
from app.evaluation.models import DecisionInputs
from app.engines.claim_understanding.models import ClaimUnderstandingResult
from app.engines.evidence.models import EvidenceRequirementResult
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult
from app.models.claim import Claim, DamageAssessment, VerificationResult


class ClaimEvaluator(IClaimEvaluator):
    """Evaluates claims using the deterministic DecisionEngine.

    This implementation wraps the DecisionEngine and adapts it to the
    existing IClaimEvaluator interface.  The DecisionEngine itself
    accepts the full suite of engine outputs — this adapter bridges
    the gap for the orchestrator's pipeline stages.
    """

    def __init__(self) -> None:
        self._engine = DecisionEngine()

    async def evaluate(
        self,
        claim: Claim,
        assessments: list[DamageAssessment],
    ) -> VerificationResult:
        """Evaluate using legacy DamageAssessment inputs.

        For full decision engine capabilities, use ``evaluate_full``
        with ``DecisionInputs`` directly.
        """
        confidence = await self.compute_confidence(assessments)
        has_damage = any(a.severity_score > 0 for a in assessments)
        return VerificationResult(
            is_valid=has_damage,
            confidence=confidence,
            flags=[],
            assessment=assessments[0] if assessments else None,
        )

    async def evaluate_full(self, inputs: DecisionInputs) -> VerificationResult:
        """Run the full DecisionEngine and return a VerificationResult.

        This method provides access to the complete decision pipeline
        with all engine outputs.
        """
        output = await self._engine.evaluate(inputs)
        confidence = 1.0 if output.claim_status == "supported" else 0.5 if output.claim_status == "contradicted" else 0.3
        return VerificationResult(
            is_valid=output.claim_status == "supported",
            confidence=confidence,
            flags=[output.risk_flags] if output.risk_flags != "none" else [],
        )

    async def compute_confidence(self, assessments: list[DamageAssessment]) -> float:
        """Compute aggregate confidence from damage assessments."""
        if not assessments:
            return 0.0
        return round(sum(a.confidence for a in assessments) / len(assessments), 2)
