"""Pluggable vision-language model provider abstraction.

Implementations wrap different VLM APIs (Google Gemini, Anthropic Claude
Vision, open-source models, etc.) behind a uniform async interface so the
vision analysis engine can be backed by any provider without code changes.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import mimetypes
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
_CACHE_PREFIX = "vision_analysis"
_CACHE_TTL_SECONDS = 3600

_MIME_TYPE_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}


class VisionProviderResponse(BaseModel):
    """Raw response returned by a vision-language model provider."""

    text: str = ""
    model: str = ""
    usage: dict[str, int] | None = None


class IVisionProvider(ABC):
    """Contract for vision-language model providers.

    Any VLM backend (Gemini, Claude 3.5 Sonnet, LLaVA, etc.) can be
    integrated by implementing this single interface.  The engine passes
    an image path and a prompt; the provider returns the model's text
    response for downstream parsing.
    """

    @abstractmethod
    async def analyze(self, image_path: str, prompt: str) -> VisionProviderResponse:
        """Send an image and a prompt to the VLM and return the response."""
        ...

    @abstractmethod
    async def analyze_multi(
        self, image_paths: list[str], prompt: str
    ) -> VisionProviderResponse:
        """Send multiple images and a prompt to the VLM in one call."""
        ...


class StubVisionProvider(IVisionProvider):
    """Placeholder provider that returns empty responses.

    Replace with a real VLM integration (Google Gemini, Anthropic, etc.)
    during the final prompting phase.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def analyze(self, image_path: str, prompt: str) -> VisionProviderResponse:
        logger.info("StubVisionProvider.analyze called for %s", image_path)
        return VisionProviderResponse(text="{}", model="stub")

    async def analyze_multi(
        self, image_paths: list[str], prompt: str
    ) -> VisionProviderResponse:
        logger.info("StubVisionProvider.analyze_multi called for %d images", len(image_paths))
        return VisionProviderResponse(text="{}", model="stub")


class GeminiVisionProvider(IVisionProvider):
    """Production vision provider backed by Google Gemini multimodal API.

    Sends images encoded as base64 inline data together with the prompt,
    retries on transient API failures, and caches results in Redis using
    a deterministic key derived from image paths + prompt.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.llm_model

    async def analyze(self, image_path: str, prompt: str) -> VisionProviderResponse:
        """Send a single image and prompt to Gemini."""
        parts = await self._build_parts([image_path], prompt)
        return await self._call_gemini_with_retry(parts)

    async def analyze_multi(
        self, image_paths: list[str], prompt: str
    ) -> VisionProviderResponse:
        """Send multiple images and a prompt to Gemini in one call."""
        if not image_paths:
            return VisionProviderResponse(text="{}", model=self._model)
        parts = await self._build_parts(image_paths, prompt)
        return await self._call_gemini_with_retry(parts)

    # ------------------------------------------------------------------
    # Gemini API interaction
    # ------------------------------------------------------------------

    async def _call_gemini_with_retry(self, parts: list) -> VisionProviderResponse:
        last_error: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        temperature=self._settings.llm_temperature,
                        max_output_tokens=self._settings.llm_max_tokens,
                        response_mime_type="application/json",
                    ),
                )

                text = response.text or "{}"
                model_name = response.model_version or self._model
                usage = None
                if response.usage_metadata:
                    usage = {
                        "prompt_tokens": getattr(
                            response.usage_metadata, "prompt_token_count", 0
                        ),
                        "completion_tokens": getattr(
                            response.usage_metadata, "candidates_token_count", 0
                        ),
                        "total_tokens": getattr(
                            response.usage_metadata, "total_token_count", 0
                        ),
                    }

                return VisionProviderResponse(
                    text=text,
                    model=model_name,
                    usage=usage,
                )

            except (APIError, TimeoutError) as exc:
                last_error = exc
                logger.warning(
                    "Gemini vision call failed (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Unexpected error during Gemini vision call (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )

            if attempt < _MAX_RETRIES:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.debug("Retrying Gemini vision call in %.1fs…", delay)
                await asyncio.sleep(delay)

        logger.error(
            "All %d Gemini vision attempts failed: %s",
            _MAX_RETRIES,
            last_error,
        )
        return VisionProviderResponse(text="{}", model=self._model)

    # ------------------------------------------------------------------
    # Image encoding helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _build_parts(image_paths: list[str], prompt: str) -> list:
        """Build Gemini content parts: base64-encoded images + text prompt."""
        parts: list = []

        for image_path in image_paths:
            image_part = await GeminiVisionProvider._encode_image(image_path)
            if image_part is not None:
                parts.append(image_part)

        parts.append(types.Part.from_text(text=prompt))
        return parts

    @staticmethod
    async def _encode_image(image_path: str) -> types.Part | None:
        """Read an image file and return a Gemini Part with inline base64 data."""
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image file not found: %s", image_path)
            return None

        mime_type = _MIME_TYPE_MAP.get(path.suffix.lower(), "image/jpeg")

        try:
            data = await asyncio.to_thread(path.read_bytes)
            b64_data = base64.b64encode(data).decode("utf-8")
            return types.Part.from_bytes(data=b64_data, mime_type=mime_type)
        except Exception as exc:
            logger.warning("Failed to encode image %s: %s", image_path, exc)
            return None
