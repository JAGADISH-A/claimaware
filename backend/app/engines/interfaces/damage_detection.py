"""Damage detection engine interface."""

from abc import ABC, abstractmethod

from app.models.claim import DamageAssessment


class IDamageDetectionEngine(ABC):
    """Contract for OpenCV/ML-based damage detection."""

    @abstractmethod
    async def detect(self, image_path: str) -> DamageAssessment:
        """Analyze an image and return damage assessment."""
        ...

    @abstractmethod
    async def batch_detect(self, image_paths: list[str]) -> list[DamageAssessment]:
        """Analyze multiple images in batch."""
        ...
