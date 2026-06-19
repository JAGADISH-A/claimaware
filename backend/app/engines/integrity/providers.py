"""Pluggable manipulation-detection provider abstraction.

Third-party or ML-based manipulation detection services implement this
interface so the integrity engine can remain provider-agnostic.

The GeminiManipulationProvider uses the Gemini VLM to analyse images
for signs of editing, compositing, or manipulation.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel

from app.config.settings import Settings
from app.logging import get_logger

logger = get_logger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 0.5

_MANIPULATION_PROMPT = """\
Analyse this image for signs of digital manipulation, editing, or
compositing.  Look for:
- Inconsistent lighting or shadows
- Cloning or copy-paste artefacts
- Edge discontinuities
- Unnatural colour gradients
- Mismatched resolution or noise patterns across regions

Respond with a JSON object:
{{
  "risk_score": 0.0 to 1.0,
  "explanation": "<brief description of any manipulation signs found>",
  "indicators": ["<list of specific signs observed>"]
}}

risk_score meaning:
  0.0 = no signs of manipulation detected
  0.3 = minor artefacts, likely benign (e.g. compression)
  0.5 = moderate signs, could be edited
  0.7 = strong signs of manipulation
  1.0 = clear evidence of tampering

Respond with JSON only.\
"""

_MIME_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}


class ManipulationProviderResponse(BaseModel):
    """Raw response from a manipulation-detection provider."""

    risk_score: float = 0.0
    explanation: str = ""
    model: str = ""


class IManipulationDetectionProvider(ABC):
    """Contract for pluggable manipulation detection backends.

    Implementations may wrap GAN detectors, error-level-analysis tools,
    ELA pipelines, or commercial APIs.  The engine will gracefully skip
    manipulation checks when no provider is configured.
    """

    @abstractmethod
    async def analyse(self, image_path: str) -> ManipulationProviderResponse:
        """Analyse a single image and return a manipulation risk score."""
        ...


class StubManipulationProvider(IManipulationDetectionProvider):
    """Placeholder that returns zero risk — used when no real provider is available."""

    async def analyse(self, image_path: str) -> ManipulationProviderResponse:
        logger.debug("StubManipulationProvider: skipping %s", image_path)
        return ManipulationProviderResponse(model="stub")


class GeminiManipulationProvider(IManipulationDetectionProvider):
    """Production manipulation detection using the Gemini VLM.

    Sends the image to Gemini with a prompt asking it to look for
    editing artefacts and manipulation signs.  Returns a risk score
    and explanation.  Retries on transient API failures.
    """

    def __init__(self, settings: Settings) -> None:
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.llm_model
        self._temperature = settings.llm_temperature

    async def analyse(self, image_path: str) -> ManipulationProviderResponse:
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image not found for manipulation check: %s", image_path)
            return ManipulationProviderResponse(model=self._model)

        image_part = await self._encode_image(image_path)
        if image_part is None:
            return ManipulationProviderResponse(model=self._model)

        parts = [image_part, types.Part.from_text(text=_MANIPULATION_PROMPT)]
        return await self._call_gemini_with_retry(parts)

    # ------------------------------------------------------------------
    # Gemini API interaction
    # ------------------------------------------------------------------

    async def _call_gemini_with_retry(
        self, parts: list
    ) -> ManipulationProviderResponse:
        last_error: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        temperature=self._temperature,
                        max_output_tokens=1024,
                        response_mime_type="application/json",
                    ),
                )

                text = response.text or "{}"
                return self._parse_response(text)

            except (APIError, TimeoutError) as exc:
                last_error = exc
                logger.warning(
                    "Gemini manipulation check failed (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Unexpected error in manipulation check (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )

            if attempt < _MAX_RETRIES:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        logger.error(
            "All %d manipulation check attempts failed: %s",
            _MAX_RETRIES,
            last_error,
        )
        return ManipulationProviderResponse(model=self._model)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, raw_text: str) -> ManipulationProviderResponse:
        parsed = self._extract_json(raw_text)
        risk_score = self._clamp_float(parsed.get("risk_score", 0.0))
        explanation = str(parsed.get("explanation", ""))
        return ManipulationProviderResponse(
            risk_score=risk_score,
            explanation=explanation,
            model=self._model,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, object]:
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

    @staticmethod
    def _clamp_float(value: object, lo: float = 0.0, hi: float = 1.0) -> float:
        try:
            return round(max(lo, min(hi, float(value))), 2)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return lo

    # ------------------------------------------------------------------
    # Image encoding
    # ------------------------------------------------------------------

    @staticmethod
    async def _encode_image(image_path: str) -> types.Part | None:
        path = Path(image_path)
        mime_type = _MIME_MAP.get(path.suffix.lower(), "image/jpeg")
        try:
            data = await asyncio.to_thread(path.read_bytes)
            b64_data = base64.b64encode(data).decode("utf-8")
            return types.Part.from_bytes(data=b64_data, mime_type=mime_type)
        except Exception as exc:
            logger.warning("Failed to encode image %s: %s", image_path, exc)
            return None
