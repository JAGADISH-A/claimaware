"""Object validation — verifies the claimed object and part are visible.

Uses the VLM provider to inspect the image and compare against the
expected object label and part extracted from the claim.  Also checks
whether damage is visible on the claimed part.
"""

from __future__ import annotations

import json
import re

from app.engines.integrity.models import ObjectValidationResult, RiskIndicator
from app.engines.integrity.prompts import OBJECT_VALIDATION_PROMPT, OBJECT_VALIDATION_SCHEMA
from app.engines.vision.providers import IVisionProvider
from app.logging import get_logger

logger = get_logger(__name__)


class ObjectValidator:
    """Checks whether the image content matches the user's claim."""

    def __init__(self, provider: IVisionProvider) -> None:
        self._provider = provider

    async def validate(
        self,
        image_path: str,
        expected_object: str,
        expected_part: str,
    ) -> ObjectValidationResult:
        """Inspect *image_path* and compare to the claimed object and part."""
        prompt = OBJECT_VALIDATION_PROMPT.format(
            expected_object=expected_object,
            expected_part=expected_part,
        )
        try:
            response = await self._provider.analyze(
                image_path, prompt, response_schema=OBJECT_VALIDATION_SCHEMA
            )
            return self._parse_response(response.text, image_path)
        except Exception:
            logger.warning("Object validation failed for %s", image_path)
            return ObjectValidationResult(image_path=image_path)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, raw_text: str, image_path: str) -> ObjectValidationResult:
        parsed = self._extract_json(raw_text)

        detected_label = str(parsed.get("detected_object", ""))
        object_matches = bool(parsed.get("object_matches_claim", True))
        part_visible = bool(parsed.get("claimed_part_visible", True))
        damage_visible = bool(parsed.get("damage_visible", True))
        confidence = self._clamp_float(parsed.get("confidence", 0.0))

        risks: list[RiskIndicator] = []
        if not object_matches:
            risks.append(RiskIndicator.WRONG_OBJECT)
        if not part_visible:
            risks.append(RiskIndicator.WRONG_OBJECT_PART)
        if not damage_visible:
            risks.append(RiskIndicator.DAMAGE_NOT_VISIBLE)

        return ObjectValidationResult(
            image_path=image_path,
            detected_object_label=detected_label,
            object_matches_claim=object_matches,
            claimed_part_visible=part_visible,
            object_confidence=confidence,
            validation_risk_indicators=risks,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, object]:
        """Extract JSON from model output, handling code fences and surrounding text."""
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

    @staticmethod
    def _clamp_float(value: object, lo: float = 0.0, hi: float = 1.0) -> float:
        try:
            return round(max(lo, min(hi, float(value))), 2)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return lo
