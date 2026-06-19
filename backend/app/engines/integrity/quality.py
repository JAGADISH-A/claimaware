"""Image quality analysis — blur, brightness, low-light, glare detection.

Uses OpenCV for all pixel-level computations so no extra dependencies
are introduced.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.engines.integrity.models import (
    ImageQualityMetrics,
    ImageQualityResult,
    RiskIndicator,
)
from app.logging import get_logger

logger = get_logger(__name__)

# Tunable thresholds — kept as module constants so they are easy to adjust.
BLUR_THRESHOLD: float = 80.0
BRIGHTNESS_LOW_THRESHOLD: float = 40.0
GLARE_THRESHOLD: float = 245.0
GLARE_RATIO_THRESHOLD: float = 0.05


class ImageQualityAnalyzer:
    """Evaluates single-image quality and emits risk indicators."""

    def __init__(
        self,
        blur_threshold: float = BLUR_THRESHOLD,
        brightness_low_threshold: float = BRIGHTNESS_LOW_THRESHOLD,
        glare_threshold: float = GLARE_THRESHOLD,
        glare_ratio_threshold: float = GLARE_RATIO_THRESHOLD,
    ) -> None:
        self._blur_threshold = blur_threshold
        self._brightness_low = brightness_low_threshold
        self._glare_threshold = glare_threshold
        self._glare_ratio_threshold = glare_ratio_threshold

    def analyse(self, image_path: str) -> ImageQualityResult:
        """Run all quality checks on *image_path* and return a result."""
        try:
            image = self._load_image(image_path)
        except Exception:
            logger.warning("Failed to load image for quality analysis: %s", image_path)
            return ImageQualityResult(image_path=image_path)

        metrics = self._compute_metrics(image)
        is_blurry = metrics.blur_score < self._blur_threshold
        brightness = metrics.brightness
        is_low_light = brightness < self._brightness_low
        has_glare = metrics.glare_ratio > self._glare_ratio_threshold

        risks: list[RiskIndicator] = []
        if is_blurry:
            risks.append(RiskIndicator.BLURRY_IMAGE)
        if is_low_light or has_glare:
            risks.append(RiskIndicator.LOW_LIGHT_OR_GLARE)
        if self._is_cropped_or_obstructed(image):
            risks.append(RiskIndicator.CROPPED_OR_OBSTRUCTED)

        logger.info(
            "Quality analysis: blur=%.1f brightness=%.1f glare=%.3f risks=%s",
            metrics.blur_score,
            brightness,
            metrics.glare_ratio,
            [r.value for r in risks],
        )

        return ImageQualityResult(
            image_path=image_path,
            metrics=metrics,
            is_blurry=is_blurry,
            is_low_light=is_low_light,
            has_glare=has_glare,
            quality_risk_indicators=risks,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_image(path: str) -> cv2.typing.MatLike:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return img

    def _compute_metrics(self, gray: cv2.typing.MatLike) -> ImageQualityMetrics:
        blur_score = self._laplacian_variance(gray)
        brightness = float(np.mean(gray))
        glare_ratio = self._compute_glare_ratio(gray)
        return ImageQualityMetrics(
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            glare_ratio=round(glare_ratio, 4),
        )

    @staticmethod
    def _laplacian_variance(gray: cv2.typing.MatLike) -> float:
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def _compute_glare_ratio(self, gray: cv2.typing.MatLike) -> float:
        total = gray.size
        if total == 0:
            return 0.0
        bright_pixels = int(np.count_nonzero(gray > self._glare_threshold))
        return bright_pixels / total

    @staticmethod
    def _is_cropped_or_obstructed(gray: cv2.typing.MatLike) -> bool:
        """Heuristic: an image is likely cropped or obstructed when a large
        contiguous region at the edges is near-black or near-white."""
        h, w = gray.shape[:2]
        if h == 0 or w == 0:
            return False
        border_width = max(1, min(h, w) // 10)
        top = gray[:border_width, :]
        bottom = gray[h - border_width :, :]
        left = gray[:, :border_width]
        right = gray[:, w - border_width :]
        for strip in (top, bottom, left, right):
            mean_val = float(np.mean(strip))
            if mean_val < 15 or mean_val > 240:
                return True
        return False
