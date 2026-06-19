"""Vision analysis engine — parses VLM output into structured damage data.

Different VLM providers are injected via the IVisionProvider interface,
keeping the engine itself provider-agnostic.
"""

from __future__ import annotations

import json
import re

from app.config.settings import Settings
from app.engines.interfaces.vision_analysis import IVisionAnalysisEngine
from app.engines.vision.models import (
    BoundingBox,
    DamagedPart,
    DetectedDamage,
    DetectedObject,
    SeverityLevel,
    VisionAnalysisResult,
)
from app.engines.vision.prompts import (
    SINGLE_IMAGE_TEMPLATE,
    VISION_ANALYSIS_SYSTEM_PROMPT,
)
from app.engines.vision.providers import IVisionProvider
from app.logging import get_logger

logger = get_logger(__name__)

_SEVERITY_ORDER: list[str] = [s.value for s in SeverityLevel]


class VisionAnalysisEngine(IVisionAnalysisEngine):
    """Extracts structured damage intelligence from images via a VLM.

    The engine constructs prompts, delegates image analysis to the
    injected ``IVisionProvider``, then parses the JSON response into a
    typed ``VisionAnalysisResult``.  Swapping the VLM backend requires
    only providing a different ``IVisionProvider`` implementation.
    """

    def __init__(self, provider: IVisionProvider, settings: Settings) -> None:
        self._provider = provider
        self._settings = settings

    async def analyse(self, image_paths: list[str]) -> VisionAnalysisResult:
        if not image_paths:
            logger.info("No images provided, returning empty result")
            return VisionAnalysisResult()

        prompt = self._build_system_prompt()
        response = await self._provider.analyze_multi(image_paths, prompt)
        result = self._parse_response(response.text, image_paths)

        logger.info(
            "Vision analysis complete: objects=%d damage=%d parts=%d severity=%s",
            len(result.detected_objects),
            len(result.detected_damage),
            len(result.damaged_parts),
            result.overall_severity.value,
        )
        return result

    async def analyse_single(self, image_path: str) -> VisionAnalysisResult:
        prompt = f"{VISION_ANALYSIS_SYSTEM_PROMPT}\n\n{SINGLE_IMAGE_TEMPLATE}"
        response = await self._provider.analyze(image_path, prompt)
        return self._parse_response(response.text, [image_path])

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_system_prompt() -> str:
        return VISION_ANALYSIS_SYSTEM_PROMPT

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw_text: str,
        image_paths: list[str],
    ) -> VisionAnalysisResult:
        parsed = self._extract_json(raw_text)

        detected_objects = self._parse_detected_objects(parsed)
        detected_damage = self._parse_detected_damage(parsed)
        damaged_parts = self._parse_damaged_parts(parsed)

        overall_severity = self._resolve_severity(
            parsed.get("overall_severity") if "overall_severity" in parsed else None,
            damaged_parts,
        )
        overall_severity_score = self._resolve_severity_score(
            parsed.get("overall_severity_score"),
            damaged_parts,
        )
        confidence = self._clamp_float(parsed.get("confidence", 0.0))

        return VisionAnalysisResult(
            detected_objects=detected_objects,
            detected_damage=detected_damage,
            damaged_parts=damaged_parts,
            overall_severity=overall_severity,
            overall_severity_score=overall_severity_score,
            confidence=confidence,
            supporting_image_ids=list(image_paths),
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, object]:
        """Best-effort extraction of a JSON object from model output."""
        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if fenced:
            text = fenced.group(1)
        try:
            result = json.loads(text)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        return {}

    # ------------------------------------------------------------------
    # Sub-task parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_detected_objects(data: dict[str, object]) -> list[DetectedObject]:
        raw = data.get("detected_objects", [])
        if not isinstance(raw, list):
            return []
        objects: list[DetectedObject] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            objects.append(
                DetectedObject(
                    label=str(item.get("label", "")),
                    confidence=VisionAnalysisEngine._clamp_float(item.get("confidence", 0.0)),
                    bounding_box=VisionAnalysisEngine._parse_bbox(item.get("bounding_box")),
                )
            )
        return objects

    @staticmethod
    def _parse_detected_damage(data: dict[str, object]) -> list[DetectedDamage]:
        raw = data.get("detected_damage", [])
        if not isinstance(raw, list):
            return []
        damages: list[DetectedDamage] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            damages.append(
                DetectedDamage(
                    damage_type=str(item.get("damage_type", "")),
                    description=str(item.get("description", "")),
                    confidence=VisionAnalysisEngine._clamp_float(item.get("confidence", 0.0)),
                    bounding_box=VisionAnalysisEngine._parse_bbox(item.get("bounding_box")),
                )
            )
        return damages

    @staticmethod
    def _parse_damaged_parts(data: dict[str, object]) -> list[DamagedPart]:
        raw = data.get("damaged_parts", [])
        if not isinstance(raw, list):
            return []
        parts: list[DamagedPart] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            severity_raw = str(item.get("severity", "none")).lower()
            severity = (
                SeverityLevel(severity_raw)
                if severity_raw in _SEVERITY_ORDER
                else SeverityLevel.NONE
            )
            parts.append(
                DamagedPart(
                    part_name=str(item.get("part_name", "")),
                    damage_type=str(item.get("damage_type", "")),
                    severity=severity,
                    severity_score=VisionAnalysisEngine._clamp_float(
                        item.get("severity_score", 0.0),
                    ),
                    confidence=VisionAnalysisEngine._clamp_float(
                        item.get("confidence", 0.0),
                    ),
                )
            )
        return parts

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_bbox(raw: object) -> BoundingBox | None:
        if not isinstance(raw, dict):
            return None
        try:
            return BoundingBox(
                x_min=VisionAnalysisEngine._clamp_float(raw.get("x_min", 0.0)),
                y_min=VisionAnalysisEngine._clamp_float(raw.get("y_min", 0.0)),
                x_max=VisionAnalysisEngine._clamp_float(raw.get("x_max", 0.0)),
                y_max=VisionAnalysisEngine._clamp_float(raw.get("y_max", 0.0)),
            )
        except (ValueError, KeyError):
            return None

    @staticmethod
    def _resolve_severity(
        overall_str: str | None,
        parts: list[DamagedPart],
    ) -> SeverityLevel:
        if overall_str is not None and overall_str in _SEVERITY_ORDER:
            return SeverityLevel(overall_str)
        if parts:
            worst = max(parts, key=lambda p: _SEVERITY_ORDER.index(p.severity.value))
            return worst.severity
        return SeverityLevel.NONE

    @staticmethod
    def _resolve_severity_score(
        raw: object | None,
        parts: list[DamagedPart],
    ) -> float:
        if isinstance(raw, (int, float)):
            return VisionAnalysisEngine._clamp_float(raw)
        if parts:
            return round(max(p.severity_score for p in parts), 2)
        return 0.0

    @staticmethod
    def _clamp_float(value: object, lo: float = 0.0, hi: float = 1.0) -> float:
        try:
            return round(max(lo, min(hi, float(value))), 2)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return lo
