"""Pluggable manipulation-detection provider abstraction.

Third-party or ML-based manipulation detection services implement this
interface so the integrity engine can remain provider-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.logging import get_logger

logger = get_logger(__name__)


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
