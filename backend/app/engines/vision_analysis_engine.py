"""Vision analysis engine — parses VLM output into structured damage data.

Different VLM providers are injected via the IVisionProvider interface,
keeping the engine itself provider-agnostic.  Includes post-processing
normalization that maps LLM outputs to exact competition-allowed values
for issue_type, object_part, and severity fields.
"""

from __future__ import annotations

import hashlib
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
    CLAIM_CONTEXT_TEMPLATE,
    SINGLE_IMAGE_TEMPLATE,
    VISION_ANALYSIS_SCHEMA,
    VISION_ANALYSIS_SYSTEM_PROMPT,
)
from app.engines.vision.providers import IVisionProvider
from app.logging import get_logger

logger = get_logger(__name__)

_SEVERITY_ORDER: list[str] = [s.value for s in SeverityLevel]

# ---------------------------------------------------------------------------
# Competition-allowed value sets
# ---------------------------------------------------------------------------

ALLOWED_ISSUE_TYPES: set[str] = {
    "dent", "broken_part", "crack", "scratch", "stain",
    "crushed_packaging", "torn_packaging", "water_damage", "unknown",
}

ALLOWED_PART_NAMES: set[str] = {
    "rear_bumper", "front_bumper", "windshield", "side_mirror", "screen",
    "door", "headlight", "hinge", "keyboard", "corner", "trackpad",
    "package_corner", "seal", "package_side", "contents", "unknown",
}

ALLOWED_SEVERITY: set[str] = {
    "none", "low", "medium", "high", "critical", "unknown",
}

# ---------------------------------------------------------------------------
# Synonym / fuzzy mapping tables
# ---------------------------------------------------------------------------

_ISSUE_TYPE_SYNONYMS: dict[str, str] = {
    "chipped": "crack",
    "chip": "crack",
    "shattered": "crack",
    "fracture": "crack",
    "fractured": "crack",
    "spider_web_crack": "crack",
    "cracked_screen": "crack",
    "broken_glass": "crack",
    "broken": "broken_part",
    "missing": "broken_part",
    "detached": "broken_part",
    "fell_off": "broken_part",
    "torn": "torn_packaging",
    "ripped": "torn_packaging",
    "open_package": "torn_packaging",
    "torn_open": "torn_packaging",
    "crushed": "crushed_packaging",
    "crumpled": "crushed_packaging",
    "dented": "dent",
    "dent_mark": "dent",
    "scrape": "scratch",
    "scraped": "scratch",
    "scuff": "scratch",
    "scuffed": "scratch",
    "abraded": "scratch",
    "mark": "scratch",
    "water_stain": "water_damage",
    "water": "water_damage",
    "liquid_damage": "water_damage",
    "liquid": "water_damage",
    "spill": "water_damage",
    "moisture": "water_damage",
    "stained": "stain",
    "discoloration": "stain",
    "discoloured": "stain",
    "discolored": "stain",
    "yellowed": "stain",
    "deformation": "dent",
    "bent": "dent",
    "smashed": "crack",
    "hole": "broken_part",
    "gash": "scratch",
}

_PART_NAME_SYNONYMS: dict[str, str] = {
    "bumper": "rear_bumper",
    "rear_bumper_area": "rear_bumper",
    "back_bumper": "rear_bumper",
    "back": "rear_bumper",
    "front_bumper_area": "front_bumper",
    "front": "front_bumper",
    "bonnet": "front_bumper",
    "hood": "front_bumper",
    "windscreen": "windshield",
    "front_glass": "windshield",
    "front_window": "windshield",
    "side_view_mirror": "side_mirror",
    "mirror": "side_mirror",
    "wing_mirror": "side_mirror",
    "rearview_mirror": "side_mirror",
    "lcd": "screen",
    "oled": "screen",
    "display": "screen",
    "display_panel": "screen",
    "display_glass": "screen",
    "door_panel": "door",
    "car_door": "door",
    "side_panel": "door",
    "head_lamp": "headlight",
    "head_lamp_assembly": "headlight",
    "light": "headlight",
    "hinge_area": "hinge",
    "screen_hinge": "hinge",
    "keyboard_area": "keyboard",
    "keys": "keyboard",
    "key_area": "keyboard",
    "corner_area": "corner",
    "laptop_corner": "corner",
    "edge": "corner",
    "trackpad_area": "trackpad",
    "touchpad": "trackpad",
    "pkg_corner": "package_corner",
    "box_corner": "package_corner",
    "package_seal": "seal",
    "seal_area": "seal",
    "tape": "seal",
    "pkg_side": "package_side",
    "box_side": "package_side",
    "package_surface": "package_side",
    "package_body": "package_side",
    "pkg_contents": "contents",
    "contents_missing": "contents",
    "product": "contents",
    "item": "contents",
    "windshield_crack": "crack",
}

# Map SeverityLevel enum values to canonical severity scores.
_SEVERITY_SCORE_MAP: dict[str, float] = {
    "none": 0.0,
    "low": 0.25,
    "medium": 0.5,
    "high": 0.75,
    "critical": 1.0,
    "unknown": 0.0,
}


class VisionAnalysisEngine(IVisionAnalysisEngine):
    """Extracts structured damage intelligence from images via a VLM.

    The engine constructs prompts, delegates image analysis to the
    injected ``IVisionProvider``, then parses the JSON response into a
    typed ``VisionAnalysisResult``.  Post-processing normalizes all
    issue-type, part-name, and severity values to the exact
    competition-allowed set.
    """

    def __init__(self, provider: IVisionProvider, settings: Settings) -> None:
        self._provider = provider
        self._settings = settings

    async def analyse(self, image_paths: list[str]) -> VisionAnalysisResult:
        return await self.analyse_with_claim(image_paths, claim_summary="")

    async def analyse_single(self, image_path: str) -> VisionAnalysisResult:
        return await self.analyse_with_claim([image_path], claim_summary="")

    async def analyse_with_claim(
        self,
        image_paths: list[str],
        claim_summary: str = "",
    ) -> VisionAnalysisResult:
        """Analyse images with optional claim context for better grounding.

        Parameters
        ----------
        image_paths:
            Paths to images to analyse.
        claim_summary:
            Optional short summary of the user's claim to help the LLM
            focus on the relevant object and damage type.
        """
        if not image_paths:
            logger.info("No images provided, returning empty result")
            return VisionAnalysisResult()

        prompt = self._build_system_prompt(claim_summary)
        response = await self._provider.analyze_multi(
            image_paths, prompt, response_schema=VISION_ANALYSIS_SCHEMA
        )
        result = self._parse_response(response.text, image_paths)

        # Post-process: normalize to exact competition values
        result = self._normalize_result(result)

        logger.info(
            "Vision analysis complete: objects=%d damage=%d parts=%d severity=%s",
            len(result.detected_objects),
            len(result.detected_damage),
            len(result.damaged_parts),
            result.overall_severity.value,
        )
        return result

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_system_prompt(self, claim_summary: str = "") -> str:
        if claim_summary:
            context = CLAIM_CONTEXT_TEMPLATE.format(claim_summary=claim_summary)
            user_prompt = (
                "Analyse the following image(s) for visible damage and "
                "identify the affected object parts.\n\n"
                f"{context}\n\n"
                "Return a JSON object matching the schema above."
            )
        else:
            user_prompt = (
                "Analyse the following image(s) for visible damage and "
                "identify the affected object parts.\n\n"
                "Return a JSON object matching the schema above."
            )
        return f"{VISION_ANALYSIS_SYSTEM_PROMPT}\n\n{user_prompt}"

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
            text = fenced.group(1).strip()

        text = text.strip()
        if not text:
            return {}

        try:
            result = json.loads(text)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                result = json.loads(text[start : end + 1])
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
    # Competition-value normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_result(result: VisionAnalysisResult) -> VisionAnalysisResult:
        """Map all free-text outputs to exact competition-allowed values."""
        # Normalize detected_damage damage_type fields
        normalized_damage = []
        for d in result.detected_damage:
            norm_type = VisionAnalysisEngine._normalize_issue_type(d.damage_type)
            normalized_damage.append(d.model_copy(update={"damage_type": norm_type}))

        # Normalize damaged_parts: part_name, damage_type, severity
        normalized_parts: list[DamagedPart] = []
        for p in result.damaged_parts:
            norm_part = VisionAnalysisEngine._normalize_part_name(p.part_name)
            norm_type = VisionAnalysisEngine._normalize_issue_type(p.damage_type)
            norm_severity = VisionAnalysisEngine._normalize_severity(p.severity.value)
            norm_score = VisionAnalysisEngine._severity_to_score(norm_severity)
            normalized_parts.append(
                p.model_copy(
                    update={
                        "part_name": norm_part,
                        "damage_type": norm_type,
                        "severity": SeverityLevel(norm_severity),
                        "severity_score": norm_score,
                    }
                )
            )

        # Normalize overall severity
        norm_overall = VisionAnalysisEngine._normalize_severity(
            result.overall_severity.value
        )

        return result.model_copy(
            update={
                "detected_damage": normalized_damage,
                "damaged_parts": normalized_parts,
                "overall_severity": SeverityLevel(norm_overall),
            }
        )

    @staticmethod
    def _normalize_issue_type(raw: str) -> str:
        """Map a raw damage-type string to the nearest competition-allowed value."""
        cleaned = raw.strip().lower().replace(" ", "_").replace("-", "_")
        if cleaned in ALLOWED_ISSUE_TYPES:
            return cleaned
        if cleaned in _ISSUE_TYPE_SYNONYMS:
            return _ISSUE_TYPE_SYNONYMS[cleaned]
        # Partial matching
        for syn, target in _ISSUE_TYPE_SYNONYMS.items():
            if syn in cleaned or cleaned in syn:
                return target
        return "unknown"

    @staticmethod
    def _normalize_part_name(raw: str) -> str:
        """Map a raw part-name string to the nearest competition-allowed value."""
        cleaned = raw.strip().lower().replace(" ", "_").replace("-", "_")
        if cleaned in ALLOWED_PART_NAMES:
            return cleaned
        if cleaned in _PART_NAME_SYNONYMS:
            return _PART_NAME_SYNONYMS[cleaned]
        # Partial matching
        for syn, target in _PART_NAME_SYNONYMS.items():
            if syn in cleaned or cleaned in syn:
                return target
        return "unknown"

    @staticmethod
    def _normalize_severity(raw: str) -> str:
        """Map a raw severity string to the nearest competition-allowed value."""
        cleaned = raw.strip().lower()
        if cleaned in ALLOWED_SEVERITY:
            return cleaned
        # Common synonyms
        severity_synonyms: dict[str, str] = {
            "moderate": "medium",
            "severe": "high",
            "minor": "low",
            "catastrophic": "critical",
            "extreme": "critical",
            "negligible": "none",
            "no_damage": "none",
            "significant": "high",
        }
        if cleaned in severity_synonyms:
            return severity_synonyms[cleaned]
        return "unknown"

    @staticmethod
    def _severity_to_score(severity: str) -> float:
        """Return the canonical score for a normalized severity string."""
        return _SEVERITY_SCORE_MAP.get(severity, 0.0)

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
