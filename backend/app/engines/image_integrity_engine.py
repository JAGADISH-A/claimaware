"""Image integrity engine — orchestrates quality, validation, and integrity checks.

All sub-modules are composed here; the engine itself contains no pixel
processing or VLM logic — it delegates to the focused helpers and
merges their results into a single ``ImageIntegrityResult``.
"""

from __future__ import annotations

from app.config.settings import Settings
from app.engines.integrity.exif import ExifInspector
from app.engines.integrity.hashing import PerceptualHasher
from app.engines.integrity.models import (
    DuplicateCheckResult,
    ExifInspectionResult,
    ImageIntegrityResult,
    ImageQualityResult,
    ManipulationRiskResult,
    ObjectValidationResult,
    RiskIndicator,
    SingleImageIntegrityResult,
)
from app.engines.integrity.providers import IManipulationDetectionProvider
from app.engines.integrity.quality import ImageQualityAnalyzer
from app.engines.integrity.validation import ObjectValidator
from app.engines.interfaces.image_integrity import IImageIntegrityEngine
from app.engines.vision.providers import IVisionProvider
from app.logging import get_logger

logger = get_logger(__name__)


class ImageIntegrityEngine(IImageIntegrityEngine):
    """Runs quality, object-validation, integrity, and manipulation checks.

    Sub-modules are injected so each can be replaced or stubbed
    independently.  When no manipulation provider is given, that
    sub-step is silently skipped.
    """

    def __init__(
        self,
        vision_provider: IVisionProvider,
        settings: Settings,
        manipulation_provider: IManipulationDetectionProvider | None = None,
    ) -> None:
        self._quality = ImageQualityAnalyzer()
        self._validator = ObjectValidator(vision_provider)
        self._hasher = PerceptualHasher()
        self._exif = ExifInspector()
        self._manipulation = manipulation_provider
        self._settings = settings

    async def verify(
        self,
        image_paths: list[str],
        expected_object: str = "",
        expected_part: str = "",
    ) -> ImageIntegrityResult:
        if not image_paths:
            logger.info("No images provided, returning empty integrity result")
            return ImageIntegrityResult()

        per_image: list[SingleImageIntegrityResult] = []

        for path in image_paths:
            single = await self._verify_single_image(path, expected_object, expected_part)
            per_image.append(single)

        duplicate_check = self._hasher.check_duplicates(image_paths)

        all_risks = self._collect_all_risks(per_image, duplicate_check)
        requires_manual = len(all_risks) > 0

        logger.info(
            "Integrity check complete: images=%d risks=%d manual_review=%s",
            len(image_paths),
            len(all_risks),
            requires_manual,
        )

        return ImageIntegrityResult(
            image_results=per_image,
            duplicate_check=duplicate_check,
            all_risk_indicators=all_risks,
            requires_manual_review=requires_manual,
        )

    async def verify_single(
        self,
        image_path: str,
        expected_object: str = "",
        expected_part: str = "",
    ) -> ImageIntegrityResult:
        single = await self._verify_single_image(image_path, expected_object, expected_part)
        all_risks = list(single.risk_indicators)
        return ImageIntegrityResult(
            image_results=[single],
            all_risk_indicators=all_risks,
            requires_manual_review=len(all_risks) > 0,
        )

    # ------------------------------------------------------------------
    # Per-image orchestration
    # ------------------------------------------------------------------

    async def _verify_single_image(
        self,
        image_path: str,
        expected_object: str,
        expected_part: str,
    ) -> SingleImageIntegrityResult:
        quality = self._quality.analyse(image_path)

        object_val: ObjectValidationResult | None = None
        if expected_object:
            object_val = await self._validator.validate(image_path, expected_object, expected_part)

        exif = self._exif.inspect(image_path)

        manipulation: ManipulationRiskResult | None = None
        if self._manipulation is not None:
            manipulation = await self._check_manipulation(image_path)

        risks = self._merge_risks(quality, object_val, exif, manipulation)

        return SingleImageIntegrityResult(
            image_path=image_path,
            quality=quality,
            object_validation=object_val,
            exif=exif,
            manipulation=manipulation,
            risk_indicators=risks,
        )

    async def _check_manipulation(self, image_path: str) -> ManipulationRiskResult | None:
        if self._manipulation is None:
            return None
        try:
            response = await self._manipulation.analyse(image_path)
            risks: list[RiskIndicator] = []
            if response.risk_score > 0.5:
                risks.append(RiskIndicator.POSSIBLE_MANIPULATION)
            return ManipulationRiskResult(
                image_path=image_path,
                risk_score=response.risk_score,
                risk_indicators=risks,
                explanation=response.explanation,
            )
        except Exception:
            logger.warning("Manipulation check failed for %s", image_path)
            return None

    # ------------------------------------------------------------------
    # Risk aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _dedup_extend(
        target: list[RiskIndicator],
        seen: set[RiskIndicator],
        source: list[RiskIndicator],
    ) -> None:
        """Append *source* risks to *target*, skipping duplicates."""
        for risk in source:
            if risk not in seen:
                seen.add(risk)
                target.append(risk)

    @staticmethod
    def _merge_risks(
        quality: ImageQualityResult,
        object_val: ObjectValidationResult | None,
        exif: ExifInspectionResult,
        manipulation: ManipulationRiskResult | None,
    ) -> list[RiskIndicator]:
        seen: set[RiskIndicator] = set()
        merged: list[RiskIndicator] = []

        ImageIntegrityEngine._dedup_extend(merged, seen, quality.quality_risk_indicators)
        if object_val is not None:
            ImageIntegrityEngine._dedup_extend(merged, seen, object_val.validation_risk_indicators)
        ImageIntegrityEngine._dedup_extend(merged, seen, exif.exif_risk_indicators)
        if manipulation is not None:
            ImageIntegrityEngine._dedup_extend(merged, seen, manipulation.risk_indicators)

        return merged

    @staticmethod
    def _collect_all_risks(
        per_image: list[SingleImageIntegrityResult],
        duplicate_check: DuplicateCheckResult,
    ) -> list[RiskIndicator]:
        seen: set[RiskIndicator] = set()
        merged: list[RiskIndicator] = []

        for risk in duplicate_check.duplicate_risk_indicators:
            if risk not in seen:
                seen.add(risk)
                merged.append(risk)

        for single in per_image:
            for risk in single.risk_indicators:
                if risk not in seen:
                    seen.add(risk)
                    merged.append(risk)

        return merged
