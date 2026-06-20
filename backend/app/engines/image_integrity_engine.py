"""Image integrity engine — orchestrates quality, validation, and integrity checks.

All sub-modules are composed here; the engine itself contains no pixel
processing or VLM logic — it delegates to the focused helpers and
merges their results into a single ``ImageIntegrityResult``.

Caches results in Redis using a deterministic key derived from image
paths + expected object/part.  Retries VLM-backed sub-modules on
transient failures.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

from app.cache.interfaces.cache_service import ICacheService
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
from app.engines.integrity.providers import (
    IManipulationDetectionProvider,
    MANIPULATION_DETECTION_SCHEMA,
)
from app.engines.integrity.quality import ImageQualityAnalyzer
from app.engines.integrity.validation import ObjectValidator
from app.engines.interfaces.image_integrity import IImageIntegrityEngine
from app.engines.vision.providers import IVisionProvider
from app.logging import get_logger

logger = get_logger(__name__)

_CACHE_PREFIX = "image_integrity"
_CACHE_TTL_SECONDS = 3600
_VLM_RETRY_DELAY = 0.3


class ImageIntegrityEngine(IImageIntegrityEngine):
    """Runs quality, object-validation, integrity, and manipulation checks.

    Sub-modules are injected so each can be replaced or stubbed
    independently.  When no manipulation provider is given, that
    sub-step is silently skipped.  Results are cached in Redis when
    a cache service is available.
    """

    def __init__(
        self,
        vision_provider: IVisionProvider,
        settings: Settings,
        manipulation_provider: IManipulationDetectionProvider | None = None,
        cache: ICacheService | None = None,
    ) -> None:
        self._quality = ImageQualityAnalyzer()
        self._validator = ObjectValidator(vision_provider)
        self._hasher = PerceptualHasher()
        self._exif = ExifInspector()
        self._manipulation = manipulation_provider
        self._settings = settings
        self._cache = cache
        manipulation_status = "enabled" if manipulation_provider else "disabled"
        logger.info(
            "ImageIntegrityEngine initialized: manipulation=%s cache=%s",
            manipulation_status,
            "enabled" if cache else "disabled",
        )

    async def verify(
        self,
        image_paths: list[str],
        expected_object: str = "",
        expected_part: str = "",
    ) -> ImageIntegrityResult:
        if not image_paths:
            logger.info("No images provided, returning empty integrity result")
            return ImageIntegrityResult()

        cache_key = self._build_cache_key(image_paths, expected_object, expected_part)
        cached = await self._get_from_cache(cache_key)
        if cached is not None:
            logger.info("Cache hit for integrity check (%d images)", len(image_paths))
            return cached

        per_image: list[SingleImageIntegrityResult] = []

        for path in image_paths:
            single = await self._verify_single_image(path, expected_object, expected_part)
            per_image.append(single)

        duplicate_check = self._hasher.check_duplicates(image_paths)

        all_risks = self._collect_all_risks(per_image, duplicate_check)
        requires_manual = len(all_risks) > 0

        result = ImageIntegrityResult(
            image_results=per_image,
            duplicate_check=duplicate_check,
            all_risk_indicators=all_risks,
            requires_manual_review=requires_manual,
        )

        await self._set_in_cache(cache_key, result)

        logger.info(
            "Integrity check complete: images=%d risks=%d manual_review=%s",
            len(image_paths),
            len(all_risks),
            requires_manual,
        )

        return result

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
            object_val = await self._validate_with_retry(
                image_path, expected_object, expected_part
            )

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

    # ------------------------------------------------------------------
    # VLM-backed sub-module retry wrappers
    # ------------------------------------------------------------------

    async def _validate_with_retry(
        self,
        image_path: str,
        expected_object: str,
        expected_part: str,
    ) -> ObjectValidationResult:
        last_error: Exception | None = None
        for attempt in range(1, self._settings.vlm_max_retries + 1):
            try:
                return await self._validator.validate(
                    image_path, expected_object, expected_part
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Object validation failed (attempt %d/%d) for %s: %s",
                    attempt,
                    self._settings.vlm_max_retries,
                    image_path,
                    exc,
                )
                if attempt < self._settings.vlm_max_retries:
                    await asyncio.sleep(_VLM_RETRY_DELAY * attempt)

        logger.warning(
            "Object validation exhausted retries for %s: %s",
            image_path,
            last_error,
        )
        return ObjectValidationResult(image_path=image_path)

    async def _check_manipulation(self, image_path: str) -> ManipulationRiskResult | None:
        if self._manipulation is None:
            return None

        last_error: Exception | None = None
        for attempt in range(1, self._settings.vlm_max_retries + 1):
            try:
                response = await self._manipulation.analyse(
                    image_path, response_schema=MANIPULATION_DETECTION_SCHEMA
                )
                risks: list[RiskIndicator] = []
                if response.risk_score > 0.5:
                    risks.append(RiskIndicator.POSSIBLE_MANIPULATION)
                return ManipulationRiskResult(
                    image_path=image_path,
                    risk_score=response.risk_score,
                    risk_indicators=risks,
                    explanation=response.explanation,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Manipulation check failed (attempt %d/%d) for %s: %s",
                    attempt,
                    self._settings.vlm_max_retries,
                    image_path,
                    exc,
                )
                if attempt < self._settings.vlm_max_retries:
                    await asyncio.sleep(_VLM_RETRY_DELAY * attempt)

        logger.warning(
            "Manipulation check exhausted retries for %s: %s",
            image_path,
            last_error,
        )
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

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_cache_key(
        image_paths: list[str],
        expected_object: str,
        expected_part: str,
    ) -> str:
        content = json.dumps({
            "paths": sorted(image_paths),
            "object": expected_object,
            "part": expected_part,
        }, sort_keys=True)
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return f"{_CACHE_PREFIX}:{content_hash}"

    async def _get_from_cache(self, key: str) -> ImageIntegrityResult | None:
        if self._cache is None:
            return None
        try:
            data = await self._cache.get(key)
            if data is None:
                return None
            return ImageIntegrityResult.model_validate(data)
        except Exception as exc:
            logger.debug("Cache read failed: %s", exc)
            return None

    async def _set_in_cache(self, key: str, result: ImageIntegrityResult) -> None:
        if self._cache is None:
            return
        try:
            await self._cache.set(
                key,
                result.model_dump(mode="json"),
                ttl_seconds=_CACHE_TTL_SECONDS,
            )
        except Exception as exc:
            logger.debug("Cache write failed: %s", exc)
