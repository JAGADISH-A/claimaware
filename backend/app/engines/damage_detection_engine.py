"""Placeholder OpenCV-based damage detection engine."""

from app.engines.interfaces.damage_detection import IDamageDetectionEngine
from app.models.claim import DamageAssessment


class OpenCVDamageDetectionEngine(IDamageDetectionEngine):
    """OpenCV placeholder — implements IDamageDetectionEngine."""

    async def detect(self, image_path: str) -> DamageAssessment:
        raise NotImplementedError("Business logic not implemented")

    async def batch_detect(self, image_paths: list[str]) -> list[DamageAssessment]:
        raise NotImplementedError("Business logic not implemented")
