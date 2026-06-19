"""LLM-powered claim understanding engine with keyword-based fallback.

Uses the Google Gemini API for structured JSON extraction, validates the
response against Pydantic models, and falls back to keyword-based
heuristics on validation failure. Integrates Redis caching and
exponential-backoff retries.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings
from app.engines.claim_understanding.models import (
    ClaimUnderstandingResult,
    ClaimedPart,
    DamageType,
)
from app.engines.claim_understanding.prompts import (
    CLAIM_UNDERSTANDING_SYSTEM_PROMPT,
    CLAIM_UNDERSTANDING_USER_TEMPLATE,
    CLAIMED_PART_KEYWORDS,
    DAMAGE_TYPE_KEYWORDS,
)
from app.engines.interfaces.claim_understanding import IClaimUnderstandingEngine
from app.logging import get_logger

logger = get_logger(__name__)

_CACHE_PREFIX = "claim_understanding"
_CACHE_TTL_SECONDS = 3600
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 0.5


class LLMClaimUnderstandingEngine(IClaimUnderstandingEngine):
    """Extracts structured meaning from free-text user claims via an LLM.

    Falls back to keyword-based heuristics when the LLM response fails
    Pydantic validation or the LLM is unreachable.
    """

    def __init__(
        self,
        settings: Settings,
        cache: ICacheService | None = None,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.llm_model

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def understand(self, user_claim: str) -> ClaimUnderstandingResult:
        if not user_claim or not user_claim.strip():
            logger.info("Empty claim received, returning default result")
            return ClaimUnderstandingResult(raw_input=user_claim)

        cache_key = self._build_cache_key(user_claim)
        cached = await self._get_from_cache(cache_key)
        if cached is not None:
            logger.info("Cache hit for claim: %s\u2026", user_claim[:40])
            return cached

        result = await self._call_llm_with_retry(user_claim)

        await self._set_in_cache(cache_key, result)

        logger.info(
            "Claim understood: damage_type=%s claimed_part=%s confidence=%.2f source=%s",
            result.damage_type.value,
            result.claimed_part.value,
            result.confidence,
            result.metadata.get("source", "unknown"),
        )
        return result

    async def understand_batch(self, user_claims: list[str]) -> list[ClaimUnderstandingResult]:
        if not user_claims:
            return []

        results: list[ClaimUnderstandingResult] = []
        for claim in user_claims:
            results.append(await self.understand(claim))
        return results

    # ------------------------------------------------------------------
    # LLM call with retry
    # ------------------------------------------------------------------

    async def _call_llm_with_retry(self, user_claim: str) -> ClaimUnderstandingResult:
        last_error: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                raw_response = await self._call_llm(user_claim)
                parsed = self._parse_llm_response(raw_response, user_claim)
                if parsed is not None:
                    return parsed
                logger.warning(
                    "LLM response validation failed (attempt %d/%d), will retry",
                    attempt,
                    _MAX_RETRIES,
                )
            except (APIError, TimeoutError) as exc:
                last_error = exc
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Unexpected error during LLM call (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )

            if attempt < _MAX_RETRIES:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.debug("Retrying in %.1fs\u2026", delay)
                await asyncio.sleep(delay)

        logger.warning(
            "All %d LLM attempts failed, falling back to keyword parser: %s",
            _MAX_RETRIES,
            last_error,
        )
        return self._keyword_fallback(user_claim)

    async def _call_llm(self, user_claim: str) -> str:
        user_prompt = CLAIM_UNDERSTANDING_USER_TEMPLATE.format(user_claim=user_claim)

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=CLAIM_UNDERSTANDING_SYSTEM_PROMPT,
                temperature=self._settings.llm_temperature,
                max_output_tokens=self._settings.llm_max_tokens,
                response_mime_type="application/json",
            ),
        )

        content = response.text
        if content is None:
            raise ValueError("LLM returned empty response content")
        return content

    # ------------------------------------------------------------------
    # Response parsing & validation
    # ------------------------------------------------------------------

    def _parse_llm_response(
        self,
        raw_response: str,
        user_claim: str,
    ) -> ClaimUnderstandingResult | None:
        try:
            data: dict[str, Any] = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse LLM JSON: %s", exc)
            return None

        try:
            damage_type = DamageType(data.get("damage_type", "other"))
        except ValueError:
            logger.warning("Invalid damage_type from LLM: %s", data.get("damage_type"))
            damage_type = DamageType.OTHER

        try:
            claimed_part = ClaimedPart(data.get("claimed_part", "other"))
        except ValueError:
            logger.warning("Invalid claimed_part from LLM: %s", data.get("claimed_part"))
            claimed_part = ClaimedPart.OTHER

        raw_confidence = data.get("confidence", 0.0)
        try:
            confidence = float(raw_confidence)
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.0

        normalized_claim = data.get("normalized_claim", "")
        if not isinstance(normalized_claim, str) or not normalized_claim.strip():
            normalized_claim = self._rewrite_claim(damage_type, claimed_part)

        result = ClaimUnderstandingResult(
            damage_type=damage_type,
            claimed_part=claimed_part,
            normalized_claim=normalized_claim.strip(),
            confidence=round(confidence, 2),
            raw_input=user_claim,
            metadata={"source": "llm"},
        )

        if not self._validate_result(result):
            return None

        return result

    @staticmethod
    def _validate_result(result: ClaimUnderstandingResult) -> bool:
        if result.damage_type not in DamageType:
            return False
        if result.claimed_part not in ClaimedPart:
            return False
        if not (0.0 <= result.confidence <= 1.0):
            return False
        if not result.normalized_claim:
            return False
        return True

    # ------------------------------------------------------------------
    # Keyword-based fallback (preserved from original implementation)
    # ------------------------------------------------------------------

    def _keyword_fallback(self, user_claim: str) -> ClaimUnderstandingResult:
        logger.info("Using keyword-based fallback for claim: %s\u2026", user_claim[:40])
        normalised = self._normalise_text(user_claim)
        damage_type = self._extract_damage_type(normalised)
        claimed_part = self._extract_claimed_part(normalised)
        normalized_claim = self._rewrite_claim(damage_type, claimed_part)
        confidence = self._compute_confidence(damage_type, claimed_part, normalised)

        return ClaimUnderstandingResult(
            damage_type=damage_type,
            claimed_part=claimed_part,
            normalized_claim=normalized_claim,
            confidence=confidence,
            raw_input=user_claim,
            metadata={"source": "keyword_fallback"},
        )

    # ------------------------------------------------------------------
    # Keyword helpers (static)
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
    def _rewrite_claim(damage_type: DamageType, claimed_part: ClaimedPart) -> str:
        part_label = claimed_part.value.replace("_", " ")
        damage_label = damage_type.value.replace("_", " ")
        return f"User reports {damage_label} to the {part_label}."

    @staticmethod
    def _compute_confidence(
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

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _build_cache_key(self, user_claim: str) -> str:
        claim_hash = hashlib.sha256(user_claim.strip().lower().encode()).hexdigest()[:16]
        return f"{_CACHE_PREFIX}:{claim_hash}"

    async def _get_from_cache(self, key: str) -> ClaimUnderstandingResult | None:
        if self._cache is None:
            return None
        try:
            data = await self._cache.get(key)
            if data is None:
                return None
            return ClaimUnderstandingResult(**data)
        except Exception as exc:
            logger.debug("Cache read failed: %s", exc)
            return None

    async def _set_in_cache(self, key: str, result: ClaimUnderstandingResult) -> None:
        if self._cache is None:
            return
        try:
            await self._cache.set(key, result.model_dump(mode="json"), ttl_seconds=_CACHE_TTL_SECONDS)
        except Exception as exc:
            logger.debug("Cache write failed: %s", exc)
