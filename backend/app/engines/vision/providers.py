"""Pluggable vision-language model provider abstraction.

Implementations wrap different VLM APIs (Google Gemini, Anthropic Claude
Vision, open-source models, etc.) behind a uniform async interface so the
vision analysis engine can be backed by any provider without code changes.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel

from app.cache.gemini_response_cache import GeminiResponseCache
from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings
from app.logging import get_logger

if TYPE_CHECKING:
    from app.core.metrics import MetricsCollector
    from app.core.rate_limiter import AsyncConcurrencyLimiter, AsyncTokenBucketRateLimiter

logger = get_logger(__name__)

_CACHE_PREFIX = "vision_analysis"
_CACHE_TTL_SECONDS = 3600

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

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
    async def analyze(
        self,
        image_path: str,
        prompt: str,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        """Send an image and a prompt to the VLM and return the response."""
        ...

    @abstractmethod
    async def analyze_multi(
        self,
        image_paths: list[str],
        prompt: str,
        response_schema: dict | None = None,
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

    async def analyze(
        self,
        image_path: str,
        prompt: str,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        logger.info("StubVisionProvider.analyze called for %s", image_path)
        return VisionProviderResponse(text="{}", model="stub")

    async def analyze_multi(
        self,
        image_paths: list[str],
        prompt: str,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        logger.info("StubVisionProvider.analyze_multi called for %d images", len(image_paths))
        return VisionProviderResponse(text="{}", model="stub")


class GeminiVisionProvider(IVisionProvider):
    """Production vision provider backed by Google Gemini multimodal API.

    Sends images encoded as base64 inline data together with the prompt,
    retries on transient API failures, and caches results in Redis using
    a deterministic key derived from image paths + prompt.
    """

    def __init__(
        self,
        settings: Settings,
        cache: ICacheService | None = None,
        rate_limiter: AsyncTokenBucketRateLimiter | None = None,
        concurrency_limiter: AsyncConcurrencyLimiter | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._settings = settings
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.llm_model
        self._cache = GeminiResponseCache(
            cache_service=cache,
            ttl_seconds=settings.redis_ttl_seconds,
        )
        self._rate_limiter = rate_limiter
        self._concurrency_limiter = concurrency_limiter
        self._metrics = metrics
        self._provider_name = "vision"
        logger.info(
            "GeminiVisionProvider initialized with model=%s cache=%s rate_limiter=%s concurrency=%s metrics=%s",
            self._model,
            "enabled" if cache else "disabled",
            "enabled" if rate_limiter else "disabled",
            "enabled" if concurrency_limiter else "disabled",
            "enabled" if metrics else "disabled",
        )

    async def analyze(
        self,
        image_path: str,
        prompt: str,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        """Send a single image and prompt to Gemini."""
        parts = await self._build_parts([image_path], prompt)
        if len(parts) < 2:
            return VisionProviderResponse(text="{}", model=self._model)
        return await self._call_gemini_with_retry(parts, response_schema=response_schema)

    async def analyze_multi(
        self,
        image_paths: list[str],
        prompt: str,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        """Send multiple images and a prompt to Gemini in one call."""
        if not image_paths:
            return VisionProviderResponse(text="{}", model=self._model)
        parts = await self._build_parts(image_paths, prompt)
        if len(parts) < 2:
            logger.warning("All images failed to encode, skipping Gemini call")
            return VisionProviderResponse(text="{}", model=self._model)
        return await self._call_gemini_with_retry(parts, response_schema=response_schema)

    # ------------------------------------------------------------------
    # Gemini API interaction
    # ------------------------------------------------------------------

    _429_MAX_RETRIES = 1
    _429_RETRY_DELAY = 5.0

    def _is_retryable_error(self, exc: Exception) -> bool:
        """Determine if an error is transient and worth retrying."""
        if isinstance(exc, TimeoutError):
            return True
        if isinstance(exc, APIError):
            status = getattr(exc, "code", None)
            if status in _RETRYABLE_STATUS_CODES:
                return True
            if status == 429:
                return True
            return False
        if isinstance(exc, ConnectionError):
            return True
        if isinstance(exc, OSError):
            return True
        return False

    def _is_rate_limit_error(self, exc: Exception) -> bool:
        """Check if error is a 429 rate limit."""
        if isinstance(exc, APIError):
            return getattr(exc, "code", None) == 429
        return False

    def _get_retry_after_delay(self, exc: Exception) -> float | None:
        """Extract Retry-After header from API error if available."""
        if isinstance(exc, APIError):
            retry_after = getattr(exc, "retry_after", None)
            if retry_after is not None:
                try:
                    return float(retry_after)
                except (TypeError, ValueError):
                    pass
        return None

    async def _call_gemini_with_retry(
        self,
        parts: list,
        response_schema: dict | None = None,
    ) -> VisionProviderResponse:
        # Build cache key from parts (prompt text + model)
        cache_key = self._build_cache_key(parts)

        # Check cache
        cached = await self._cache.get(cache_key)
        if cached is not None:
            if self._metrics is not None:
                self._metrics.record_cache_hit(self._provider_name)
            return VisionProviderResponse(
                text=cached.get("text", ""),
                model=cached.get("model", self._model),
                usage=cached.get("usage"),
            )

        if self._metrics is not None:
            self._metrics.record_cache_miss(self._provider_name)

        last_error: Exception | None = None
        rate_limit_retries = 0

        for attempt in range(1, self._settings.llm_max_retries + 1):
            try:
                # Acquire rate limiter and concurrency limiter before API call
                if self._rate_limiter is not None:
                    await self._rate_limiter.acquire()
                if self._concurrency_limiter is not None:
                    await self._concurrency_limiter.acquire()

                api_start = time.monotonic()
                try:
                    config_kwargs = {
                        "temperature": self._settings.llm_temperature,
                        "max_output_tokens": self._settings.llm_max_tokens,
                        "response_mime_type": "application/json",
                    }
                    if response_schema is not None:
                        config_kwargs["response_schema"] = response_schema

                    response = await self._client.aio.models.generate_content(
                        model=self._model,
                        contents=parts,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                finally:
                    api_latency_ms = (time.monotonic() - api_start) * 1000
                    # Always release concurrency limiter
                    if self._concurrency_limiter is not None:
                        self._concurrency_limiter.release()

                # Record successful API call metrics
                if self._metrics is not None:
                    self._metrics.record_api_call(
                        self._provider_name,
                        api_latency_ms,
                        success=True,
                        retried=attempt > 1,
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

                # Store in cache before returning
                await self._cache.set(
                    cache_key, text=text, model=model_name, usage=usage
                )

                return VisionProviderResponse(
                    text=text,
                    model=model_name,
                    usage=usage,
                )

            except (APIError, TimeoutError) as exc:
                last_error = exc
                if self._metrics is not None:
                    self._metrics.record_api_call(
                        self._provider_name,
                        api_latency_ms,
                        success=False,
                        retried=attempt > 1,
                    )
                if self._is_rate_limit_error(exc):
                    rate_limit_retries += 1
                    if rate_limit_retries > self._429_MAX_RETRIES:
                        logger.warning(
                            "Rate limit (429) exceeded max retries (%d), returning empty",
                            self._429_MAX_RETRIES,
                        )
                        break
                    delay = self._get_retry_after_delay(exc) or self._429_RETRY_DELAY
                    logger.warning(
                        "Gemini rate limited (429), retrying in %.1fs (attempt %d/%d)",
                        delay, rate_limit_retries, self._429_MAX_RETRIES,
                    )
                    await asyncio.sleep(delay)
                    continue
                if not self._is_retryable_error(exc):
                    logger.warning(
                        "Gemini vision call failed with non-retryable error: %s",
                        exc,
                    )
                    break
                logger.warning(
                    "Gemini vision call failed (attempt %d/%d): %s",
                    attempt,
                    self._settings.llm_max_retries,
                    exc,
                )
            except Exception as exc:
                last_error = exc
                if self._metrics is not None:
                    self._metrics.record_api_call(
                        self._provider_name,
                        api_latency_ms,
                        success=False,
                        retried=attempt > 1,
                    )
                if not self._is_retryable_error(exc):
                    logger.warning(
                        "Gemini vision call failed with non-retryable error: %s",
                        exc,
                    )
                    break
                logger.warning(
                    "Unexpected error during Gemini vision call (attempt %d/%d): %s",
                    attempt,
                    self._settings.llm_max_retries,
                    exc,
                )

            if attempt < self._settings.llm_max_retries:
                delay = self._settings.llm_retry_base_delay * (2 ** (attempt - 1))
                logger.debug("Retrying Gemini vision call in %.1fs...", delay)
                await asyncio.sleep(delay)

        logger.error(
            "All %d Gemini vision attempts failed: %s",
            self._settings.llm_max_retries,
            last_error,
        )
        return VisionProviderResponse(text="{}", model=self._model)

    # ------------------------------------------------------------------
    # Cache key generation
    # ------------------------------------------------------------------

    def _build_cache_key(self, parts: list) -> str:
        """Generate a deterministic cache key from request parts."""
        import hashlib as _hashlib

        # Extract prompt text from parts (last part is always the text)
        prompt_text = ""
        image_hashes: list[str] = []

        for part in parts:
            if hasattr(part, "text") and part.text:
                prompt_text = part.text
            elif hasattr(part, "inline_data") and part.inline_data:
                # Hash image data for cache key
                if hasattr(part.inline_data, "data"):
                    raw = part.inline_data.data
                    if isinstance(raw, str):
                        raw = raw.encode()
                    img_hash = _hashlib.sha256(raw).hexdigest()[:16]
                    image_hashes.append(img_hash)

        return self._cache.build_key(
            model=self._model,
            prompt_text=prompt_text,
            image_hashes=image_hashes if image_hashes else None,
        )

    # ------------------------------------------------------------------
    # Image encoding helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _build_parts(image_paths: list[str], prompt: str) -> list:
        """Build Gemini content parts: base64-encoded images + text prompt."""
        parts: list = []
        skipped = 0

        for image_path in image_paths:
            image_part = await GeminiVisionProvider._encode_image(image_path)
            if image_part is not None:
                parts.append(image_part)
            else:
                skipped += 1

        if skipped > 0:
            logger.warning(
                "Skipped %d/%d images (not found or unreadable)", skipped, len(image_paths)
            )

        parts.append(types.Part.from_text(text=prompt))
        return parts

    @staticmethod
    async def _encode_image(image_path: str) -> types.Part | None:
        """Read an image file and return a Gemini Part with inline base64 data."""
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image file not found: %s", image_path)
            return None

        if not path.is_file():
            logger.warning("Path is not a file: %s", image_path)
            return None

        mime_type = _MIME_TYPE_MAP.get(path.suffix.lower(), "image/jpeg")

        try:
            data = await asyncio.to_thread(path.read_bytes)
            if len(data) == 0:
                logger.warning("Image file is empty: %s", image_path)
                return None
            b64_data = base64.b64encode(data).decode("utf-8")
            return types.Part.from_bytes(data=b64_data, mime_type=mime_type)
        except PermissionError:
            logger.warning("Permission denied reading image: %s", image_path)
            return None
        except OSError as exc:
            logger.warning("OS error reading image %s: %s", image_path, exc)
            return None
        except Exception as exc:
            logger.warning("Failed to encode image %s: %s", image_path, exc)
            return None
