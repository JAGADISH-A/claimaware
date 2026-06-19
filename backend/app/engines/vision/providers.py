"""Pluggable vision-language model provider abstraction.

Implementations wrap different VLM APIs (OpenAI GPT-4V, Anthropic Claude
Vision, open-source models, etc.) behind a uniform async interface so the
vision analysis engine can be backed by any provider without code changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.config.settings import Settings
from app.logging import get_logger

logger = get_logger(__name__)


class VisionProviderResponse(BaseModel):
    """Raw response returned by a vision-language model provider."""

    text: str = ""
    model: str = ""
    usage: dict[str, int] | None = None


class IVisionProvider(ABC):
    """Contract for vision-language model providers.

    Any VLM backend (GPT-4o, Claude 3.5 Sonnet, LLaVA, etc.) can be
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

    Replace with a real VLM integration (OpenAI, Anthropic, etc.)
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
