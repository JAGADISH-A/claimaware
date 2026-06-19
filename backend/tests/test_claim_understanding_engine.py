"""Unit tests for the LLM-powered claim understanding engine."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.cache.memory_cache import InMemoryCacheService
from app.config.settings import Settings
from app.engines.claim_understanding.models import (
    ClaimUnderstandingResult,
    ClaimedPart,
    DamageType,
)
from app.engines.claim_understanding_engine import LLMClaimUnderstandingEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        llm_model="gemini-2.0-flash-001",
        llm_temperature=0.0,
        llm_max_tokens=1024,
    )


@pytest.fixture
def cache() -> InMemoryCacheService:
    return InMemoryCacheService()


@pytest.fixture
def engine(settings: Settings, cache: InMemoryCacheService) -> LLMClaimUnderstandingEngine:
    return LLMClaimUnderstandingEngine(settings=settings, cache=cache)


def _make_llm_response(damage_type: str = "crack", claimed_part: str = "screen", **overrides: Any) -> str:
    payload = {
        "damage_type": damage_type,
        "claimed_part": claimed_part,
        "normalized_claim": f"User reports {damage_type.replace('_', ' ')} to the {claimed_part.replace('_', ' ')}.",
        "confidence": 0.9,
        **overrides,
    }
    return json.dumps(payload)


def _mock_gemini_response(content: str) -> MagicMock:
    response = MagicMock()
    response.text = content
    return response


# ---------------------------------------------------------------------------
# Empty / edge-case claims
# ---------------------------------------------------------------------------

class TestEdgeCases:
    async def test_empty_string_returns_default(self, engine: LLMClaimUnderstandingEngine):
        result = await engine.understand("")
        assert result.damage_type == DamageType.OTHER
        assert result.claimed_part == ClaimedPart.OTHER
        assert result.confidence == 0.0

    async def test_whitespace_only_returns_default(self, engine: LLMClaimUnderstandingEngine):
        result = await engine.understand("   ")
        assert result.damage_type == DamageType.OTHER
        assert result.raw_input == "   "

    async def test_batch_empty_list(self, engine: LLMClaimUnderstandingEngine):
        results = await engine.understand_batch([])
        assert results == []

    async def test_batch_single_item(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("scratch", "back_cover"))
            results = await engine.understand_batch(["scratched back cover"])
            assert len(results) == 1
            assert results[0].damage_type == DamageType.SCRATCH


# ---------------------------------------------------------------------------
# Successful LLM extraction
# ---------------------------------------------------------------------------

class TestLLMExtraction:
    async def test_valid_llm_response(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("dent", "battery"))
            result = await engine.understand("My battery has a dent in it")

            assert result.damage_type == DamageType.DENT
            assert result.claimed_part == ClaimedPart.BATTERY
            assert result.confidence == 0.9
            assert result.metadata.get("source") == "llm"
            assert "dent" in result.normalized_claim.lower()

    async def test_llm_returns_other_damage_type(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("other", "other", confidence=0.3))
            result = await engine.understand("Something happened to my thing")

            assert result.damage_type == DamageType.OTHER
            assert result.claimed_part == ClaimedPart.OTHER
            assert result.confidence == 0.3

    async def test_all_valid_damage_types(self, engine: LLMClaimUnderstandingEngine):
        for dtype in DamageType:
            if dtype == DamageType.OTHER:
                continue
            with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
                mock_generate.return_value = _mock_gemini_response(_make_llm_response(dtype.value, "screen"))
                result = await engine.understand(f"cracked {dtype.value} screen")
                assert result.damage_type == dtype

    async def test_all_valid_claimed_parts(self, engine: LLMClaimUnderstandingEngine):
        for part in ClaimedPart:
            if part == ClaimedPart.OTHER:
                continue
            with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
                mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", part.value))
                result = await engine.understand(f"cracked {part.value}")
                assert result.claimed_part == part


# ---------------------------------------------------------------------------
# Validation & fallback
# ---------------------------------------------------------------------------

class TestValidationFallback:
    async def test_invalid_json_falls_back_to_keyword(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response("not valid json {{{")
            result = await engine.understand("cracked screen")

            assert result.metadata.get("source") == "keyword_fallback"
            assert result.damage_type == DamageType.CRACK
            assert result.claimed_part == ClaimedPart.SCREEN

    async def test_invalid_damage_type_coerced_to_other(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(
                _make_llm_response("invalid_type", "screen")
            )
            result = await engine.understand("cracked screen")

            assert result.damage_type == DamageType.OTHER
            assert result.claimed_part == ClaimedPart.SCREEN
            assert result.metadata.get("source") == "llm"

    async def test_invalid_claimed_part_coerced_to_other(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(
                _make_llm_response("crack", "invalid_part")
            )
            result = await engine.understand("cracked screen")

            assert result.claimed_part == ClaimedPart.OTHER
            assert result.damage_type == DamageType.CRACK
            assert result.metadata.get("source") == "llm"

    async def test_empty_normalized_claim_gets_rewritten(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            payload = {
                "damage_type": "crack",
                "claimed_part": "screen",
                "normalized_claim": "",
                "confidence": 0.8,
            }
            mock_generate.return_value = _mock_gemini_response(json.dumps(payload))
            result = await engine.understand("screen cracked")

            assert "crack" in result.normalized_claim.lower()
            assert "screen" in result.normalized_claim.lower()

    async def test_confidence_clamped_above_one(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(
                _make_llm_response("crack", "screen", confidence=5.0)
            )
            result = await engine.understand("cracked screen")
            assert result.confidence == 1.0

    async def test_confidence_clamped_below_zero(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(
                _make_llm_response("crack", "screen", confidence=-1.0)
            )
            result = await engine.understand("cracked screen")
            assert result.confidence == 0.0

    async def test_non_numeric_confidence_coerced_to_zero(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(
                _make_llm_response("crack", "screen", confidence="high")
            )
            result = await engine.understand("cracked screen")

            assert result.confidence == 0.0
            assert result.damage_type == DamageType.CRACK
            assert result.claimed_part == ClaimedPart.SCREEN
            assert result.metadata.get("source") == "llm"


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------

class TestRetryLogic:
    async def test_retries_on_api_error(self, engine: LLMClaimUnderstandingEngine):
        from google.genai.errors import APIError

        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            error = APIError(code=500, response_json={"error": "internal error"})
            mock_generate.side_effect = [
                error,
                _mock_gemini_response(_make_llm_response("crack", "screen")),
            ]
            result = await engine.understand("cracked screen")

            assert result.damage_type == DamageType.CRACK
            assert result.claimed_part == ClaimedPart.SCREEN
            assert mock_generate.call_count == 2

    async def test_retries_on_timeout_error(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.side_effect = [
                TimeoutError("request timed out"),
                _mock_gemini_response(_make_llm_response("scratch", "camera")),
            ]
            result = await engine.understand("scratched camera lens")

            assert result.damage_type == DamageType.SCRATCH
            assert mock_generate.call_count == 2

    async def test_falls_back_after_all_retries_exhausted(self, engine: LLMClaimUnderstandingEngine):
        from google.genai.errors import APIError

        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.side_effect = APIError(code=500, response_json={"error": "internal error"})
            result = await engine.understand("dented battery")

            assert result.metadata.get("source") == "keyword_fallback"
            assert result.damage_type == DamageType.DENT
            assert result.claimed_part == ClaimedPart.BATTERY
            assert mock_generate.call_count == 3

    async def test_falls_back_on_empty_llm_content(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            response = MagicMock()
            response.text = None
            mock_generate.return_value = response

            result = await engine.understand("broken speaker")

            assert result.metadata.get("source") == "keyword_fallback"


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestCaching:
    async def test_result_is_cached(self, engine: LLMClaimUnderstandingEngine, cache: InMemoryCacheService):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("burn", "frame"))
            result1 = await engine.understand("burned phone frame")

            assert mock_generate.call_count == 1

            result2 = await engine.understand("burned phone frame")
            assert mock_generate.call_count == 1
            assert result2.damage_type == result1.damage_type
            assert result2.claimed_part == result1.claimed_part

    async def test_cache_miss_for_different_claims(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("burn", "frame"))
            await engine.understand("burned phone frame")
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("scratch", "screen"))
            await engine.understand("scratched screen")

            assert mock_generate.call_count == 2

    async def test_cache_disabled_when_none(self, settings: Settings):
        engine = LLMClaimUnderstandingEngine(settings=settings, cache=None)
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("dent", "button"))
            await engine.understand("dented power button")
            await engine.understand("dented power button")

            assert mock_generate.call_count == 2

    async def test_cache_returns_valid_model(self, engine: LLMClaimUnderstandingEngine, cache: InMemoryCacheService):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", "lens"))
            await engine.understand("cracked camera lens")
            result2 = await engine.understand("cracked camera lens")

            assert isinstance(result2, ClaimUnderstandingResult)
            assert result2.damage_type == DamageType.CRACK
            assert result2.claimed_part == ClaimedPart.LENS

    async def test_cache_handles_corrupt_data_gracefully(self, engine: LLMClaimUnderstandingEngine, cache: InMemoryCacheService):
        await cache.set("claim_understanding:abc123", {"invalid": "data"})
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", "lens"))
            result = await engine.understand("cracked lens")

            assert result.damage_type == DamageType.CRACK
            assert mock_generate.call_count == 1


# ---------------------------------------------------------------------------
# Keyword fallback correctness
# ---------------------------------------------------------------------------

class TestKeywordFallback:
    @pytest.mark.parametrize(
        "claim,expected_damage,expected_part",
        [
            ("cracked screen", DamageType.CRACK, ClaimedPart.SCREEN),
            ("scratched back cover", DamageType.SCRATCH, ClaimedPart.BACK_COVER),
            ("dented battery", DamageType.DENT, ClaimedPart.BATTERY),
            ("water damaged speaker", DamageType.WATER_DAMAGE, ClaimedPart.SPEAKER),
            ("burned camera", DamageType.BURN, ClaimedPart.CAMERA),
            ("missing charging port", DamageType.MISSING_PART, ClaimedPart.CHARGING_PORT),
            ("discolored display", DamageType.DISCOLORATION, ClaimedPart.SCREEN),
            ("broken microphone not working", DamageType.MALFUNCTION, ClaimedPart.MICROPHONE),
            ("screen is completely shattered", DamageType.CRACK, ClaimedPart.SCREEN),
        ],
    )
    async def test_keyword_fallback_extractions(
        self,
        engine: LLMClaimUnderstandingEngine,
        claim: str,
        expected_damage: DamageType,
        expected_part: ClaimedPart,
    ):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.side_effect = Exception("LLM unavailable")
            result = await engine.understand(claim)

            assert result.damage_type == expected_damage
            assert result.claimed_part == expected_part
            assert result.metadata.get("source") == "keyword_fallback"

    async def test_keyword_fallback_confidence_calculation(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.side_effect = Exception("LLM unavailable")

            result = await engine.understand("cracked screen")
            assert result.confidence == 0.9

            result = await engine.understand("my screen has a nasty crack")
            assert result.confidence == 1.0

            result = await engine.understand("something happened")
            assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# Structured output contract
# ---------------------------------------------------------------------------

class TestStructuredOutput:
    async def test_result_is_valid_pydantic_model(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", "screen"))
            result = await engine.understand("cracked screen")

            assert isinstance(result, ClaimUnderstandingResult)
            data = result.model_dump()
            assert "damage_type" in data
            assert "claimed_part" in data
            assert "normalized_claim" in data
            assert "confidence" in data
            assert "raw_input" in data
            assert "metadata" in data

    async def test_raw_input_preserved(self, engine: LLMClaimUnderstandingEngine):
        original = "My phone screen is CRACKED and shattered!"
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", "screen"))
            result = await engine.understand(original)

            assert result.raw_input == original

    async def test_no_decision_made(self, engine: LLMClaimUnderstandingEngine):
        with patch.object(engine._client.aio.models, "generate_content", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = _mock_gemini_response(_make_llm_response("crack", "screen"))
            result = await engine.understand("cracked screen")

            data = result.model_dump()
            assert "decision" not in data
            assert "verdict" not in data
            assert "approved" not in data
