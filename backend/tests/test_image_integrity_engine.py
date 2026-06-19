"""Unit tests for the Image Integrity Engine and its sub-modules."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
import numpy as np
import pytest

from app.config.settings import Settings
from app.engines.integrity.exif import ExifInspector
from app.engines.integrity.hashing import PerceptualHasher
from app.engines.integrity.models import (
    ExifInspectionResult,
    ImageIntegrityResult,
    ImageQualityResult,
    ManipulationRiskResult,
    ObjectValidationResult,
    RiskIndicator,
    SingleImageIntegrityResult,
)
from app.engines.integrity.providers import (
    GeminiManipulationProvider,
    ManipulationProviderResponse,
    StubManipulationProvider,
)
from app.engines.integrity.quality import ImageQualityAnalyzer
from app.engines.integrity.validation import ObjectValidator
from app.engines.image_integrity_engine import ImageIntegrityEngine
from app.engines.vision.providers import VisionProviderResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_test_image(
    path: Path,
    width: int = 200,
    height: int = 200,
    brightness: int = 128,
    blur: bool = False,
) -> None:
    """Create a simple test image at *path*."""
    if blur:
        img = np.full((height, width, 3), brightness, dtype=np.uint8)
        img = cv2.GaussianBlur(img, (51, 51), 30)
    else:
        img = np.full((height, width, 3), brightness, dtype=np.uint8)
        # Add some texture so it's not perfectly uniform
        noise = np.random.randint(0, 30, (height, width, 3), dtype=np.uint8)
        img = cv2.add(img, noise)
    cv2.imwrite(str(path), img)


def _create_dark_image(path: Path) -> None:
    """Create a very dark test image."""
    img = np.full((200, 200, 3), 15, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _create_bright_image(path: Path) -> None:
    """Create an overexposed test image."""
    img = np.full((200, 200, 3), 250, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _create_blurry_image(path: Path) -> None:
    """Create a blurry test image."""
    _create_test_image(path, blur=True)


def _create_sharp_image(path: Path) -> None:
    """Create a sharp test image."""
    _create_test_image(path, blur=False)


def _mock_vision_provider_response(text: str) -> VisionProviderResponse:
    return VisionProviderResponse(text=text, model="test-model")


# ---------------------------------------------------------------------------
# RiskIndicator enum
# ---------------------------------------------------------------------------

class TestRiskIndicator:
    def test_all_competition_values_present(self) -> None:
        expected = {
            "blurry_image",
            "cropped_or_obstructed",
            "low_light_or_glare",
            "wrong_object",
            "wrong_object_part",
            "damage_not_visible",
            "possible_manipulation",
            "non_original_image",
            "manual_review_required",
        }
        actual = {ri.value for ri in RiskIndicator}
        assert expected == actual

    def test_risk_indicator_is_string_enum(self) -> None:
        for ri in RiskIndicator:
            assert isinstance(ri, str)


# ---------------------------------------------------------------------------
# ImageQualityAnalyzer
# ---------------------------------------------------------------------------

class TestImageQualityAnalyzer:
    def test_sharp_image_not_blurry(self, tmp_path: Path) -> None:
        img_path = tmp_path / "sharp.jpg"
        _create_sharp_image(img_path)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert result.is_blurry is False
        assert RiskIndicator.BLURRY_IMAGE not in result.quality_risk_indicators

    def test_blurry_image_detected(self, tmp_path: Path) -> None:
        img_path = tmp_path / "blurry.jpg"
        _create_blurry_image(img_path)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert result.is_blurry is True
        assert RiskIndicator.BLURRY_IMAGE in result.quality_risk_indicators

    def test_dark_image_detected(self, tmp_path: Path) -> None:
        img_path = tmp_path / "dark.jpg"
        _create_dark_image(img_path)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert result.is_low_light is True
        assert RiskIndicator.LOW_LIGHT_OR_GLARE in result.quality_risk_indicators

    def test_bright_image_has_glare(self, tmp_path: Path) -> None:
        img_path = tmp_path / "bright.jpg"
        _create_bright_image(img_path)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert result.has_glare is True
        assert RiskIndicator.LOW_LIGHT_OR_GLARE in result.quality_risk_indicators

    def test_missing_file_returns_empty_result(self, tmp_path: Path) -> None:
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(tmp_path / "nonexistent.jpg"))
        assert result.is_blurry is False
        assert result.quality_risk_indicators == []

    def test_metrics_are_within_bounds(self, tmp_path: Path) -> None:
        img_path = tmp_path / "normal.jpg"
        _create_test_image(img_path)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert 0.0 <= result.metrics.blur_score
        assert 0.0 <= result.metrics.brightness <= 255.0
        assert 0.0 <= result.metrics.glare_ratio <= 1.0

    def test_cropped_or_obstructed_detected(self, tmp_path: Path) -> None:
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[20:180, 20:180] = 128
        img_path = tmp_path / "cropped.jpg"
        cv2.imwrite(str(img_path), img)
        analyzer = ImageQualityAnalyzer()
        result = analyzer.analyse(str(img_path))
        assert RiskIndicator.CROPPED_OR_OBSTRUCTED in result.quality_risk_indicators


# ---------------------------------------------------------------------------
# ObjectValidator
# ---------------------------------------------------------------------------

class TestObjectValidator:
    @pytest.mark.asyncio
    async def test_matching_object_no_risk(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        response_json = json.dumps({
            "detected_object": "car",
            "object_matches_claim": True,
            "claimed_part_visible": True,
            "damage_visible": True,
            "confidence": 0.95,
        })
        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = _mock_vision_provider_response(response_json)
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert result.object_matches_claim is True
        assert result.claimed_part_visible is True
        assert result.validation_risk_indicators == []

    @pytest.mark.asyncio
    async def test_wrong_object_detected(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        response_json = json.dumps({
            "detected_object": "laptop",
            "object_matches_claim": False,
            "claimed_part_visible": True,
            "damage_visible": True,
            "confidence": 0.9,
        })
        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = _mock_vision_provider_response(response_json)
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert RiskIndicator.WRONG_OBJECT in result.validation_risk_indicators

    @pytest.mark.asyncio
    async def test_wrong_part_detected(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        response_json = json.dumps({
            "detected_object": "car",
            "object_matches_claim": True,
            "claimed_part_visible": False,
            "damage_visible": True,
            "confidence": 0.85,
        })
        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = _mock_vision_provider_response(response_json)
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert RiskIndicator.WRONG_OBJECT_PART in result.validation_risk_indicators

    @pytest.mark.asyncio
    async def test_damage_not_visible_detected(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        response_json = json.dumps({
            "detected_object": "car",
            "object_matches_claim": True,
            "claimed_part_visible": True,
            "damage_visible": False,
            "confidence": 0.8,
        })
        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = _mock_vision_provider_response(response_json)
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert RiskIndicator.DAMAGE_NOT_VISIBLE in result.validation_risk_indicators

    @pytest.mark.asyncio
    async def test_provider_failure_returns_empty(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.side_effect = RuntimeError("API down")
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert result.validation_risk_indicators == []

    @pytest.mark.asyncio
    async def test_malformed_json_returns_empty(self, tmp_path: Path) -> None:
        from app.engines.vision.providers import StubVisionProvider

        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = StubVisionProvider(Settings(gemini_api_key="test"))
        validator = ObjectValidator(provider)

        with patch.object(provider, "analyze", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = _mock_vision_provider_response("not json at all")
            result = await validator.validate(str(img_path), "car", "rear_bumper")

        assert result.object_matches_claim is True
        assert result.claimed_part_visible is True


# ---------------------------------------------------------------------------
# PerceptualHasher
# ---------------------------------------------------------------------------

class TestPerceptualHasher:
    def test_duplicate_images_detected(self, tmp_path: Path) -> None:
        img_path1 = tmp_path / "img1.jpg"
        img_path2 = tmp_path / "img2.jpg"
        _create_test_image(img_path1)
        # Copy exact same image
        img_path2.write_bytes(img_path1.read_bytes())

        hasher = PerceptualHasher()
        result = hasher.check_duplicates([str(img_path1), str(img_path2)])

        assert len(result.duplicate_groups) == 1
        assert RiskIndicator.NON_ORIGINAL_IMAGE in result.duplicate_risk_indicators

    def test_different_images_no_duplicates(self, tmp_path: Path) -> None:
        img_path1 = tmp_path / "img1.jpg"
        img_path2 = tmp_path / "img2.jpg"
        _create_test_image(img_path1, brightness=50)
        _create_test_image(img_path2, brightness=200)

        hasher = PerceptualHasher()
        result = hasher.check_duplicates([str(img_path1), str(img_path2)])

        assert len(result.duplicate_groups) == 0
        assert RiskIndicator.NON_ORIGINAL_IMAGE not in result.duplicate_risk_indicators

    def test_empty_list_returns_empty(self) -> None:
        hasher = PerceptualHasher()
        result = hasher.check_duplicates([])
        assert result.duplicate_groups == []

    def test_single_image_no_duplicates(self, tmp_path: Path) -> None:
        img_path = tmp_path / "img.jpg"
        _create_test_image(img_path)
        hasher = PerceptualHasher()
        result = hasher.check_duplicates([str(img_path)])
        assert len(result.duplicate_groups) == 0

    def test_hashes_are_hex_strings(self, tmp_path: Path) -> None:
        img_path = tmp_path / "img.jpg"
        _create_test_image(img_path)
        hasher = PerceptualHasher()
        result = hasher.check_duplicates([str(img_path)])
        for path, h in result.image_hashes.items():
            assert len(h) > 0
            int(h, 16)  # Should not raise

    def test_missing_file_produces_empty_hash(self, tmp_path: Path) -> None:
        hasher = PerceptualHasher()
        result = hasher.check_duplicates([str(tmp_path / "missing.jpg")])
        assert result.image_hashes[str(tmp_path / "missing.jpg")] == ""


# ---------------------------------------------------------------------------
# ExifInspector
# ---------------------------------------------------------------------------

class TestExifInspector:
    def test_image_without_exif(self, tmp_path: Path) -> None:
        img_path = tmp_path / "no_exif.jpg"
        _create_test_image(img_path)
        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert result.has_exif is False
        assert RiskIndicator.MANUAL_REVIEW_REQUIRED in result.exif_risk_indicators

    def test_image_with_exif_timestamp(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "with_exif.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.DateTimeOriginal] = "2025:06:15 10:30:00"
        exif_data[ExifBase.Make] = "Canon"
        exif_data[ExifBase.Model] = "EOS R5"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert result.has_exif is True
        assert result.original_timestamp == "2025:06:15 10:30:00"
        assert result.camera_make == "Canon"
        assert result.camera_model == "EOS R5"

    def test_screenshot_detected(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "screenshot.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.Software] = "Snipping Tool"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert result.suspected_screenshot is True
        assert RiskIndicator.NON_ORIGINAL_IMAGE in result.exif_risk_indicators

    def test_photoshop_modification_detected(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "photoshopped.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.Software] = "Adobe Photoshop 25.0"
        exif_data[ExifBase.DateTimeOriginal] = "2025:01:01 12:00:00"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert RiskIndicator.POSSIBLE_MANIPULATION in result.exif_risk_indicators

    def test_future_timestamp_suspicious(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "future.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.DateTimeOriginal] = "2099:01:01 00:00:00"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert RiskIndicator.MANUAL_REVIEW_REQUIRED in result.exif_risk_indicators

    def test_old_timestamp_suspicious(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "old.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.DateTimeOriginal] = "1990:01:01 00:00:00"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        assert RiskIndicator.MANUAL_REVIEW_REQUIRED in result.exif_risk_indicators

    def test_valid_timestamp_no_risk(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        img_path = tmp_path / "valid.jpg"
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        exif_data = img.getexif()
        exif_data[ExifBase.DateTimeOriginal] = "2025:03:15 14:30:00"
        img.save(str(img_path), exif=exif_data.tobytes())

        inspector = ExifInspector()
        result = inspector.inspect(str(img_path))
        # Only should have no timestamp-related risks
        assert result.original_timestamp == "2025:03:15 14:30:00"
        assert RiskIndicator.MANUAL_REVIEW_REQUIRED not in result.exif_risk_indicators


# ---------------------------------------------------------------------------
# StubManipulationProvider
# ---------------------------------------------------------------------------

class TestStubManipulationProvider:
    @pytest.mark.asyncio
    async def test_returns_zero_risk(self) -> None:
        provider = StubManipulationProvider()
        result = await provider.analyse("/any/path.jpg")
        assert result.risk_score == 0.0
        assert result.model == "stub"


# ---------------------------------------------------------------------------
# GeminiManipulationProvider
# ---------------------------------------------------------------------------

class TestGeminiManipulationProvider:
    @pytest.fixture
    def settings(self) -> Settings:
        return Settings(
            gemini_api_key="test-key",
            llm_model="gemini-2.0-flash-001",
            llm_temperature=0.0,
        )

    @pytest.mark.asyncio
    async def test_analyse_returns_risk_score(self, settings: Settings, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = GeminiManipulationProvider(settings)
        response_text = json.dumps({
            "risk_score": 0.3,
            "explanation": "Minor compression artefacts detected.",
            "indicators": ["compression"],
        })
        mock_response = MagicMock()
        mock_response.text = response_text

        with patch.object(
            provider._client.aio.models, "generate_content",
            new_callable=AsyncMock, return_value=mock_response,
        ):
            result = await provider.analyse(str(img_path))

        assert result.risk_score == 0.3
        assert "compression" in result.explanation

    @pytest.mark.asyncio
    async def test_analyse_missing_file(self, settings: Settings) -> None:
        provider = GeminiManipulationProvider(settings)
        result = await provider.analyse("/nonexistent/image.jpg")
        assert result.risk_score == 0.0

    @pytest.mark.asyncio
    async def test_analyse_retries_on_error(self, settings: Settings, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        provider = GeminiManipulationProvider(settings)

        from google.genai.errors import APIError
        error = APIError(code=429, response_json={"error": {"message": "rate limited"}})
        success = MagicMock()
        success.text = json.dumps({"risk_score": 0.1, "explanation": "ok"})

        call_count = 0

        async def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise error
            return success

        with patch.object(provider._client.aio.models, "generate_content", side_effect=side_effect):
            result = await provider.analyse(str(img_path))

        assert call_count == 3
        assert result.risk_score == 0.1


# ---------------------------------------------------------------------------
# ImageIntegrityEngine
# ---------------------------------------------------------------------------

class TestImageIntegrityEngine:
    def _make_engine(self, cache=None):
        from app.engines.vision.providers import StubVisionProvider

        settings = Settings(gemini_api_key="test-key")
        provider = StubVisionProvider(settings)
        return ImageIntegrityEngine(
            vision_provider=provider,
            settings=settings,
            manipulation_provider=StubManipulationProvider(),
            cache=cache,
        )

    @pytest.mark.asyncio
    async def test_verify_empty_images(self) -> None:
        engine = self._make_engine()
        result = await engine.verify([])
        assert result.image_results == []
        assert result.all_risk_indicators == []

    @pytest.mark.asyncio
    async def test_verify_single_image_quality_checks(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_sharp_image(img_path)

        engine = self._make_engine()
        result = await engine.verify([str(img_path)])

        assert len(result.image_results) == 1
        single = result.image_results[0]
        assert single.image_path == str(img_path)
        assert single.quality.is_blurry is False

    @pytest.mark.asyncio
    async def test_verify_single_blurry_image(self, tmp_path: Path) -> None:
        img_path = tmp_path / "blurry.jpg"
        _create_blurry_image(img_path)

        engine = self._make_engine()
        result = await engine.verify([str(img_path)])

        assert RiskIndicator.BLURRY_IMAGE in result.all_risk_indicators

    @pytest.mark.asyncio
    async def test_verify_with_expected_object_calls_validator(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        engine = self._make_engine()

        with patch.object(
            engine._validator, "validate", new_callable=AsyncMock
        ) as mock_validate:
            mock_validate.return_value = ObjectValidationResult(
                image_path=str(img_path),
                object_matches_claim=True,
                claimed_part_visible=True,
            )
            result = await engine.verify(
                [str(img_path)], expected_object="car", expected_part="door"
            )

        mock_validate.assert_called_once()
        assert len(result.image_results) == 1

    @pytest.mark.asyncio
    async def test_verify_skips_validation_when_no_expected_object(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        engine = self._make_engine()

        with patch.object(
            engine._validator, "validate", new_callable=AsyncMock
        ) as mock_validate:
            result = await engine.verify([str(img_path)])

        mock_validate.assert_not_called()

    @pytest.mark.asyncio
    async def test_verify_caches_result(self, tmp_path: Path) -> None:
        from app.cache.memory_cache import InMemoryCacheService

        img_path = tmp_path / "test.jpg"
        _create_sharp_image(img_path)

        cache = InMemoryCacheService()
        engine = self._make_engine(cache=cache)

        result1 = await engine.verify([str(img_path)])
        result2 = await engine.verify([str(img_path)])

        assert result1.all_risk_indicators == result2.all_risk_indicators

    @pytest.mark.asyncio
    async def test_verify_single_returns_correct_structure(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_sharp_image(img_path)

        engine = self._make_engine()
        result = await engine.verify_single(str(img_path))

        assert len(result.image_results) == 1
        assert result.image_results[0].image_path == str(img_path)

    @pytest.mark.asyncio
    async def test_multiple_images_risks_deduplicated(self, tmp_path: Path) -> None:
        img1 = tmp_path / "blurry1.jpg"
        img2 = tmp_path / "blurry2.jpg"
        _create_blurry_image(img1)
        _create_blurry_image(img2)

        engine = self._make_engine()
        result = await engine.verify([str(img1), str(img2)])

        # BLURRY_IMAGE should appear only once in the deduplicated list
        blurry_count = sum(
            1 for r in result.all_risk_indicators if r == RiskIndicator.BLURRY_IMAGE
        )
        assert blurry_count == 1

    @pytest.mark.asyncio
    async def test_requires_manual_review_true_when_risks_present(self, tmp_path: Path) -> None:
        img_path = tmp_path / "blurry.jpg"
        _create_blurry_image(img_path)

        engine = self._make_engine()
        result = await engine.verify([str(img_path)])

        assert result.requires_manual_review is True

    @pytest.mark.asyncio
    async def test_requires_manual_review_false_when_clean(self, tmp_path: Path) -> None:
        from PIL import Image
        from PIL.ExifTags import Base as ExifBase

        # Create a textured image with OpenCV (not blurry)
        img_path = tmp_path / "clean.jpg"
        _create_sharp_image(img_path)

        # Re-open with Pillow and re-save with valid EXIF
        pil_img = Image.open(str(img_path))
        exif_data = pil_img.getexif()
        exif_data[ExifBase.DateTimeOriginal] = "2025:03:15 14:30:00"
        pil_img.save(str(img_path), exif=exif_data.tobytes())

        engine = self._make_engine()
        result = await engine.verify([str(img_path)])

        assert result.requires_manual_review is False

    @pytest.mark.asyncio
    async def test_manipulation_provider_called(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        mock_provider = AsyncMock(spec=StubManipulationProvider)
        mock_provider.analyse.return_value = ManipulationProviderResponse(
            risk_score=0.8, explanation="Signs of editing"
        )

        settings = Settings(gemini_api_key="test-key")
        from app.engines.vision.providers import StubVisionProvider
        vision_provider = StubVisionProvider(settings)

        engine = ImageIntegrityEngine(
            vision_provider=vision_provider,
            settings=settings,
            manipulation_provider=mock_provider,
        )

        result = await engine.verify([str(img_path)])

        mock_provider.analyse.assert_called_once()
        assert RiskIndicator.POSSIBLE_MANIPULATION in result.all_risk_indicators

    @pytest.mark.asyncio
    async def test_manipulation_skipped_when_none(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test.jpg"
        _create_test_image(img_path)

        settings = Settings(gemini_api_key="test-key")
        from app.engines.vision.providers import StubVisionProvider
        vision_provider = StubVisionProvider(settings)

        engine = ImageIntegrityEngine(
            vision_provider=vision_provider,
            settings=settings,
            manipulation_provider=None,
        )

        result = await engine.verify([str(img_path)])

        single = result.image_results[0]
        assert single.manipulation is None
