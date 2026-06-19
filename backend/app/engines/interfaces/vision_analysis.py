"""Vision analysis engine interface."""

from abc import ABC, abstractmethod

from app.engines.vision.models import VisionAnalysisResult


class IVisionAnalysisEngine(ABC):
    """Contract for multi-image damage vision analysis."""

    @abstractmethod
    async def analyse(self, image_paths: list[str]) -> VisionAnalysisResult:
        """Analyse one or more images and return a structured damage report.

        Detects objects, locates visible damage, identifies the affected
        parts, estimates severity, and references the source images.
        """
        ...

    @abstractmethod
    async def analyse_single(self, image_path: str) -> VisionAnalysisResult:
        """Convenience method for analysing a single image."""
        ...
