"""Image integrity engine interface."""

from abc import ABC, abstractmethod

from app.engines.integrity.models import ImageIntegrityResult


class IImageIntegrityEngine(ABC):
    """Contract for multi-image integrity and authenticity analysis."""

    @abstractmethod
    async def verify(
        self,
        image_paths: list[str],
        expected_object: str = "",
        expected_part: str = "",
    ) -> ImageIntegrityResult:
        """Run quality, validation, integrity, and optional manipulation
        checks across the supplied images and return a unified report.
        """
        ...

    @abstractmethod
    async def verify_single(
        self,
        image_path: str,
        expected_object: str = "",
        expected_part: str = "",
    ) -> ImageIntegrityResult:
        """Convenience method for verifying a single image."""
        ...
