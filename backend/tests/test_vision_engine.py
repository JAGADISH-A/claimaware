"""Tests for GeminiVisionProvider and competition-value normalization."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import Settings
from app.engines.vision.models import (
    DamagedPart,
    DetectedDamage,
    SeverityLevel,
    VisionAnalysisResult,
)
from app.engines.vision.providers import GeminiVisionProvider, VisionProviderResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        llm_model="gemini-2.5-flash",
        llm_temperature=0.0,
        llm_max_tokens=1024,
    )


@pytest.fixture
def provider(settings: Settings) -> GeminiVisionProvider:
    return GeminiVisionProvider(settings=settings)


def _mock_gemini_response(text: str) -> MagicMock:
    response = MagicMock()
    response.text = text
    response.model_version = "gemini-2.5-flash"
    response.usage_metadata = MagicMock(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
    )
    return response


# ---------------------------------------------------------------------------
# Provider: analyze
# ---------------------------------------------------------------------------

class TestGeminiVisionProviderAnalyze:
    @pytest.mark.asyncio
    async def test_analyze_returns_parsed_json(self, provider: GeminiVisionProvider, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

        llm_output = json.dumps({
            "detected_objects": [{"label": "car", "confidence": 0.95}],
            "detected_damage": [{"damage_type": "dent", "description": "rear dent", "confidence": 0.9}],
            "damaged_parts": [{"part_name": "rear_bumper", "damage_type": "dent", "severity": "medium", "severity_score": 0.5, "confidence": 0.85}],
            "overall_severity": "medium",
            "overall_severity_score": 0.5,
            "confidence": 0.9,
        })

        mock_response = _mock_gemini_response(llm_output)
        with patch.object(
            provider._client.aio.models, "generate_content", new_callable=AsyncMock, return_value=mock_response
        ):
            result = await provider.analyze(str(img), "Analyse for damage.")

        assert isinstance(result, VisionProviderResponse)
        assert "rear_bumper" in result.text
        assert result.model == provider._model
        assert result.usage is not None
        assert result.usage["total_tokens"] == 150

    @pytest.mark.asyncio
    async def test_analyze_returns_empty_json_on_missing_file(self, provider: GeminiVisionProvider) -> None:
        result = await provider.analyze("/nonexistent/image.jpg", "prompt")
        assert result.text == "{}"

    @pytest.mark.asyncio
    async def test_analyze_retries_on_api_error(self, provider: GeminiVisionProvider, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

        from google.genai.errors import APIError

        error = APIError(code=429, response_json={"error": {"message": "rate limited"}})
        success = _mock_gemini_response(json.dumps({"ok": True}))

        call_count = 0

        async def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise error
            return success

        with patch.object(provider._client.aio.models, "generate_content", side_effect=side_effect):
            result = await provider.analyze(str(img), "prompt")

        assert call_count == 2
        assert "ok" in result.text


# ---------------------------------------------------------------------------
# Provider: analyze_multi
# ---------------------------------------------------------------------------

class TestGeminiVisionProviderAnalyzeMulti:
    @pytest.mark.asyncio
    async def test_analyze_multi_empty_list(self, provider: GeminiVisionProvider) -> None:
        result = await provider.analyze_multi([], "prompt")
        assert result.text == "{}"

    @pytest.mark.asyncio
    async def test_analyze_multi_sends_all_images(self, provider: GeminiVisionProvider, tmp_path: Path) -> None:
        for i in range(3):
            (tmp_path / f"img_{i}.jpg").write_bytes(b"\xff\xd8\xff\xe0fake")

        llm_output = json.dumps({"overall_severity": "low"})
        mock_response = _mock_gemini_response(llm_output)

        with patch.object(
            provider._client.aio.models, "generate_content", new_callable=AsyncMock, return_value=mock_response
        ) as mock_gen:
            paths = [str(tmp_path / f"img_{i}.jpg") for i in range(3)]
            result = await provider.analyze_multi(paths, "Analyse these images.")

        assert "low" in result.text
        # Verify the call was made with parts including all 3 images
        call_args = mock_gen.call_args
        contents = call_args.kwargs.get("contents") or call_args.args[0]
        # 3 image parts + 1 text part
        assert len(contents) == 4


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class TestNormalization:
    """Tests for the competition-value normalization in VisionAnalysisEngine."""

    def _make_engine(self):
        from app.engines.vision_analysis_engine import VisionAnalysisEngine
        from app.engines.vision.providers import StubVisionProvider

        settings = Settings(gemini_api_key="test-key")
        provider = StubVisionProvider(settings=settings)
        return VisionAnalysisEngine(provider=provider, settings=settings)

    def test_normalize_issue_type_direct_match(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_issue_type("dent") == "dent"
        assert engine._normalize_issue_type("crack") == "crack"
        assert engine._normalize_issue_type("scratch") == "scratch"
        assert engine._normalize_issue_type("broken_part") == "broken_part"

    def test_normalize_issue_type_synonyms(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_issue_type("shattered") == "crack"
        assert engine._normalize_issue_type("dented") == "dent"
        assert engine._normalize_issue_type("scrape") == "scratch"
        assert engine._normalize_issue_type("missing") == "broken_part"
        assert engine._normalize_issue_type("torn") == "torn_packaging"
        assert engine._normalize_issue_type("crushed") == "crushed_packaging"
        assert engine._normalize_issue_type("water") == "water_damage"

    def test_normalize_issue_type_unknown(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_issue_type("totally_unknown_value") == "unknown"

    def test_normalize_part_name_direct_match(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_part_name("screen") == "screen"
        assert engine._normalize_part_name("rear_bumper") == "rear_bumper"
        assert engine._normalize_part_name("door") == "door"

    def test_normalize_part_name_synonyms(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_part_name("bumper") == "rear_bumper"
        assert engine._normalize_part_name("mirror") == "side_mirror"
        assert engine._normalize_part_name("windscreen") == "windshield"
        assert engine._normalize_part_name("display") == "screen"
        assert engine._normalize_part_name("touchpad") == "trackpad"
        assert engine._normalize_part_name("seal_area") == "seal"

    def test_normalize_part_name_unknown(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_part_name("mysterious_component") == "unknown"

    def test_normalize_severity_direct_match(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_severity("low") == "low"
        assert engine._normalize_severity("medium") == "medium"
        assert engine._normalize_severity("high") == "high"
        assert engine._normalize_severity("critical") == "critical"
        assert engine._normalize_severity("none") == "none"
        assert engine._normalize_severity("unknown") == "unknown"

    def test_normalize_severity_synonyms(self) -> None:
        engine = self._make_engine()
        assert engine._normalize_severity("moderate") == "medium"
        assert engine._normalize_severity("severe") == "high"
        assert engine._normalize_severity("minor") == "low"
        assert engine._normalize_severity("catastrophic") == "critical"

    def test_normalize_result_applies_all_normalizations(self) -> None:
        engine = self._make_engine()
        result = VisionAnalysisResult(
            detected_damage=[
                DetectedDamage(damage_type="shattered", description="glass crack", confidence=0.9),
            ],
            damaged_parts=[
                DamagedPart(
                    part_name="bumper",
                    damage_type="scrape",
                    severity=SeverityLevel.MEDIUM,
                    severity_score=0.5,
                    confidence=0.8,
                ),
            ],
            overall_severity=SeverityLevel.MEDIUM,
            overall_severity_score=0.5,
            confidence=0.85,
        )

        normalized = engine._normalize_result(result)

        assert normalized.detected_damage[0].damage_type == "crack"
        assert normalized.damaged_parts[0].part_name == "rear_bumper"
        assert normalized.damaged_parts[0].damage_type == "scratch"
        assert normalized.damaged_parts[0].severity == SeverityLevel.MEDIUM
        assert normalized.overall_severity == SeverityLevel.MEDIUM

    def test_severity_to_score(self) -> None:
        engine = self._make_engine()
        assert engine._severity_to_score("none") == 0.0
        assert engine._severity_to_score("low") == 0.25
        assert engine._severity_to_score("medium") == 0.5
        assert engine._severity_to_score("high") == 0.75
        assert engine._severity_to_score("critical") == 1.0


# ---------------------------------------------------------------------------
# VisionAnalysisEngine integration
# ---------------------------------------------------------------------------

class TestVisionAnalysisEngine:
    def _make_engine(self):
        from app.engines.vision_analysis_engine import VisionAnalysisEngine
        from app.engines.vision.providers import StubVisionProvider

        settings = Settings(gemini_api_key="test-key")
        provider = StubVisionProvider(settings=settings)
        return VisionAnalysisEngine(provider=provider, settings=settings), provider

    @pytest.mark.asyncio
    async def test_analyse_with_claim_includes_context_in_prompt(self) -> None:
        engine, provider = self._make_engine()

        captured_prompt: list[str] = []

        async def fake_analyze_multi(image_paths, prompt, response_schema=None):
            captured_prompt.append(prompt)
            return VisionProviderResponse(text="{}", model="stub")

        provider.analyze_multi = fake_analyze_multi
        await engine.analyse_with_claim(["img1.jpg"], claim_summary="Screen is cracked")
        assert len(captured_prompt) == 1
        assert "Screen is cracked" in captured_prompt[0]

    @pytest.mark.asyncio
    async def test_analyse_with_empty_images_returns_empty(self) -> None:
        engine, _ = self._make_engine()
        result = await engine.analyse_with_claim([], claim_summary="test")
        assert result.detected_objects == []
        assert result.overall_severity == SeverityLevel.NONE
