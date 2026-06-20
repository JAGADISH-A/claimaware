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

# JSON Schema for structured output — matches the prompt's expected format
MANIPULATION_DETECTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "risk_score": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "0.0 = no manipulation, 1.0 = clear tampering.",
        },
        "explanation": {
            "type": "string",
            "description": "Brief description of manipulation signs found.",
        },
        "indicators": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific signs of manipulation observed.",
        },
    },
    "required": ["risk_score", "explanation", "indicators"],
}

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
    async def analyse(
        self,
        image_path: str,
        response_schema: dict | None = None,
    ) -> ManipulationProviderResponse:
        """Analyse a single image and return a manipulation risk score."""
        ...


class StubManipulationProvider(IManipulationDetectionProvider):
    """Placeholder that returns zero risk — used when no real provider is available."""

    async def analyse(
        self,
        image_path: str,
        response_schema: dict | None = None,
    ) -> ManipulationProviderResponse:
        logger.debug("StubManipulationProvider: skipping %s", image_path)
        return ManipulationProviderResponse(model="stub")


class GeminiManipulationProvider(IManipulationDetectionProvider):
    """Production manipulation detection using the Gemini VLM.

    Sends the image to Gemini with a prompt asking it to look for
    editing artefacts and manipulation signs.  Returns a risk score
    and explanation.  Retries on transient API failures.
    """

    _RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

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
        self._temperature = settings.llm_temperature
        self._cache = GeminiResponseCache(
            cache_service=cache,
            ttl_seconds=settings.redis_ttl_seconds,
        )
        self._rate_limiter = rate_limiter
        self._concurrency_limiter = concurrency_limiter
        self._metrics = metrics
        self._provider_name = "manipulation"
        logger.info(
            "GeminiManipulationProvider initialized with model=%s cache=%s rate_limiter=%s concurrency=%s metrics=%s",
            self._model,
            "enabled" if cache else "disabled",
            "enabled" if rate_limiter else "disabled",
            "enabled" if concurrency_limiter else "disabled",
            "enabled" if metrics else "disabled",
        )

    def _is_retryable_error(self, exc: Exception) -> bool:
        """Determine if an error is transient and worth retrying."""
        if isinstance(exc, TimeoutError):
            return True
        if isinstance(exc, APIError):
            status = getattr(exc, "code", None)
            return status in self._RETRYABLE_STATUS_CODES
        if isinstance(exc, (ConnectionError, OSError)):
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

    async def analyse(
        self,
        image_path: str,
        response_schema: dict | None = None,
    ) -> ManipulationProviderResponse:
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image not found for manipulation check: %s", image_path)
            return ManipulationProviderResponse(model=self._model)

        if not path.is_file():
            logger.warning("Path is not a file for manipulation check: %s", image_path)
            return ManipulationProviderResponse(model=self._model)

        image_part = await self._encode_image(image_path)
        if image_part is None:
            return ManipulationProviderResponse(model=self._model)

        parts = [image_part, types.Part.from_text(text=_MANIPULATION_PROMPT)]
        return await self._call_gemini_with_retry(parts, response_schema=response_schema)

    # ------------------------------------------------------------------
    # Gemini API interaction
    # ------------------------------------------------------------------

    async def _call_gemini_with_retry(
        self,
        parts: list,
        response_schema: dict | None = None,
    ) -> ManipulationProviderResponse:
        # Build cache key from parts (prompt text + model)
        cache_key = self._build_cache_key(parts)

        # Check cache
        cached = await self._cache.get(cache_key)
        if cached is not None:
            if self._metrics is not None:
                self._metrics.record_cache_hit(self._provider_name)
            return ManipulationProviderResponse(
                risk_score=cached.get("risk_score", 0.0),
                explanation=cached.get("explanation", ""),
                model=cached.get("model", self._model),
            )

        if self._metrics is not None:
            self._metrics.record_cache_miss(self._provider_name)

        last_error: Exception | None = None
        rate_limit_retries = 0
        _429_MAX_RETRIES = 1
        _429_RETRY_DELAY = 5.0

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
                        "temperature": self._temperature,
                        "max_output_tokens": 1024,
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
                result = self._parse_response(text)

                # Store in cache before returning
                await self._cache.set(
                    cache_key,
                    text=text,
                    model=self._model,
                    usage=None,
                )

                return result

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
                    if rate_limit_retries > _429_MAX_RETRIES:
                        logger.warning(
                            "Rate limit (429) exceeded max retries (%d), returning empty",
                            _429_MAX_RETRIES,
                        )
                        break
                    delay = self._get_retry_after_delay(exc) or _429_RETRY_DELAY
                    logger.warning(
                        "Gemini rate limited (429), retrying in %.1fs (attempt %d/%d)",
                        delay, rate_limit_retries, _429_MAX_RETRIES,
                    )
                    await asyncio.sleep(delay)
                    continue
                if not self._is_retryable_error(exc):
                    logger.warning(
                        "Gemini manipulation check failed with non-retryable error: %s",
                        exc,
                    )
                    break
                logger.warning(
                    "Gemini manipulation check failed (attempt %d/%d): %s",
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
                        "Gemini manipulation check failed with non-retryable error: %s",
                        exc,
                    )
                    break
                logger.warning(
                    "Unexpected error in manipulation check (attempt %d/%d): %s",
                    attempt,
                    self._settings.llm_max_retries,
                    exc,
                )

            if attempt < self._settings.llm_max_retries:
                delay = self._settings.llm_retry_base_delay * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        logger.error(
            "All %d manipulation check attempts failed: %s",
            self._settings.llm_max_retries,
            last_error,
        )
        return ManipulationProviderResponse(model=self._model)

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

    # ------------------------------------------------------------------
    # Image encoding
    # ------------------------------------------------------------------

    @staticmethod
    async def _encode_image(image_path: str) -> types.Part | None:
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image not found: %s", image_path)
            return None

        mime_type = _MIME_MAP.get(path.suffix.lower(), "image/jpeg")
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
