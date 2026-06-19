"""Placeholder claim understanding engine with keyword-based fallback.

This implementation uses a simple keyword-matching heuristic as a
stand-in for the final LLM-backed engine.  The LLM integration will
replace the keyword logic while preserving the same public contract.
"""

from __future__ import annotations

import re

from app.config.settings import Settings
from app.engines.claim_understanding.models import (
    ClaimUnderstandingResult,
    ClaimedPart,
    DamageType,
)
from app.engines.claim_understanding.prompts import (
    CLAIMED_PART_KEYWORDS,
    DAMAGE_TYPE_KEYWORDS,
)
from app.engines.interfaces.claim_understanding import IClaimUnderstandingEngine
from app.logging import get_logger

logger = get_logger(__name__)


class LLMClaimUnderstandingEngine(IClaimUnderstandingEngine):
    """Extracts structured meaning from free-text user claims.

    Currently uses keyword-based heuristics as a placeholder.
    Will be replaced with an LLM prompt during the final prompting phase.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def understand(self, user_claim: str) -> ClaimUnderstandingResult:
        if not user_claim or not user_claim.strip():
            logger.info("Empty claim received, returning default result")
            return ClaimUnderstandingResult(raw_input=user_claim)

        normalised = self._normalise_text(user_claim)
        damage_type = self._extract_damage_type(normalised)
        claimed_part = self._extract_claimed_part(normalised)
        normalized_claim = self._rewrite_claim(normalised, damage_type, claimed_part)
        confidence = self._compute_confidence(damage_type, claimed_part, normalised)

        logger.info(
            "Claim understood: damage_type=%s claimed_part=%s confidence=%.2f",
            damage_type.value,
            claimed_part.value,
            confidence,
        )

        return ClaimUnderstandingResult(
            damage_type=damage_type,
            claimed_part=claimed_part,
            normalized_claim=normalized_claim,
            confidence=confidence,
            raw_input=user_claim,
        )

    async def understand_batch(self, user_claims: list[str]) -> list[ClaimUnderstandingResult]:
        return [await self.understand(claim) for claim in user_claims]

    # ------------------------------------------------------------------
    # Private helpers (keyword-based placeholder logic)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_text(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _extract_damage_type(text: str) -> DamageType:
        best_match = DamageType.OTHER
        best_length = 0
        for damage_type, keywords in DAMAGE_TYPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text and len(keyword) > best_length:
                    best_match = DamageType(damage_type)
                    best_length = len(keyword)
        return best_match

    @staticmethod
    def _extract_claimed_part(text: str) -> ClaimedPart:
        best_match = ClaimedPart.OTHER
        best_length = 0
        for part, keywords in CLAIMED_PART_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text and len(keyword) > best_length:
                    best_match = ClaimedPart(part)
                    best_length = len(keyword)
        return best_match

    @staticmethod
    def _rewrite_claim(
        normalised: str,
        damage_type: DamageType,
        claimed_part: ClaimedPart,
    ) -> str:
        part_label = claimed_part.value.replace("_", " ")
        damage_label = damage_type.value.replace("_", " ")
        return f"User reports {damage_label} to the {part_label}."

    def _compute_confidence(
        self,
        damage_type: DamageType,
        claimed_part: ClaimedPart,
        text: str,
    ) -> float:
        score = 0.0
        if damage_type is not DamageType.OTHER:
            score += 0.45
        if claimed_part is not ClaimedPart.OTHER:
            score += 0.45
        if len(text.split()) >= 3:
            score += 0.10
        return round(min(score, 1.0), 2)
