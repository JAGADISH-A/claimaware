"""EXIF metadata inspection for image provenance checks.

Uses Pillow when available for full EXIF parsing; falls back to a
minimal OpenCV-based header sniff when Pillow is not installed.

Detects:
- Missing EXIF / missing timestamps
- Suspicious timestamps (future dates, very old dates)
- Modification metadata (Photoshop, GIMP, etc.)
- Suspected screenshots
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.engines.integrity.models import ExifInspectionResult, RiskIndicator
from app.logging import get_logger

logger = get_logger(__name__)

_SCREENSHOT_KEYWORDS: frozenset[str] = frozenset({
    "screenshot",
    "screen shot",
    "snipping tool",
    "grab",
    "preview",
    "photoshop",
    "gimp",
    "paint.net",
})

_MODIFICATION_KEYWORDS: frozenset[str] = frozenset({
    "photoshop",
    "gimp",
    "paint.net",
    "affinity",
    "lightroom",
    "snapseed",
    "vSCO",
    "afterlight",
    "facetune",
    "meitu",
    "picsart",
    "pixlr",
    "canva",
    "fotor",
    "befunky",
})

# Timestamps before this year are considered suspicious for modern claims.
_MIN_REASONABLE_YEAR = 2005


class ExifInspector:
    """Reads EXIF metadata and flags suspicious provenance signals."""

    def inspect(self, image_path: str) -> ExifInspectionResult:
        """Parse EXIF from *image_path* and return structured metadata."""
        try:
            return self._inspect_with_pillow(image_path)
        except ImportError:
            logger.debug("Pillow not available, using fallback EXIF reader")
            return self._inspect_fallback(image_path)
        except Exception:
            logger.warning("EXIF inspection failed for %s", image_path)
            return ExifInspectionResult(image_path=image_path)

    # ------------------------------------------------------------------
    # Pillow-based implementation
    # ------------------------------------------------------------------

    @staticmethod
    def _inspect_with_pillow(image_path: str) -> ExifInspectionResult:
        from PIL import Image
        from PIL.ExifTags import TAGS

        img = Image.open(image_path)
        raw_exif = img.getexif() if hasattr(img, "getexif") else {}
        if not raw_exif:
            return ExifInspectionResult(
                image_path=image_path,
                has_exif=False,
                exif_risk_indicators=[RiskIndicator.MANUAL_REVIEW_REQUIRED],
            )

        tags: dict[str, object] = {}
        for tag_id, value in raw_exif.items():
            tag_name = TAGS.get(tag_id, str(tag_id))
            tags[tag_name] = value

        camera_make = str(tags.get("Make", "")).strip() or None
        camera_model = str(tags.get("Model", "")).strip() or None
        software = str(tags.get("Software", "")).strip() or None
        original_timestamp = str(tags.get("DateTimeOriginal", "")).strip() or None

        gps_ifd = raw_exif.get(0x8825)
        gps_present = gps_ifd is not None

        suspected_screenshot = False
        if software:
            suspected_screenshot = any(
                kw in software.lower() for kw in _SCREENSHOT_KEYWORDS
            )

        suspected_modification = False
        if software:
            suspected_modification = any(
                kw in software.lower() for kw in _MODIFICATION_KEYWORDS
            )

        timestamp_suspicious = ExifInspector._is_timestamp_suspicious(original_timestamp)

        risks: list[RiskIndicator] = []
        if suspected_screenshot:
            risks.append(RiskIndicator.NON_ORIGINAL_IMAGE)
        if suspected_modification:
            risks.append(RiskIndicator.POSSIBLE_MANIPULATION)
        if not original_timestamp:
            risks.append(RiskIndicator.MANUAL_REVIEW_REQUIRED)
        elif timestamp_suspicious:
            risks.append(RiskIndicator.MANUAL_REVIEW_REQUIRED)

        return ExifInspectionResult(
            image_path=image_path,
            has_exif=True,
            original_timestamp=original_timestamp,
            camera_make=camera_make,
            camera_model=camera_model,
            software=software,
            gps_present=gps_present,
            suspected_screenshot=suspected_screenshot,
            exif_risk_indicators=risks,
        )

    # ------------------------------------------------------------------
    # Fallback (no Pillow)
    # ------------------------------------------------------------------

    @staticmethod
    def _inspect_fallback(image_path: str) -> ExifInspectionResult:
        """Minimal check without Pillow — just verifies the file opens."""
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            return ExifInspectionResult(image_path=image_path)

        return ExifInspectionResult(
            image_path=image_path,
            has_exif=False,
            exif_risk_indicators=[RiskIndicator.MANUAL_REVIEW_REQUIRED],
        )

    # ------------------------------------------------------------------
    # Timestamp validation
    # ------------------------------------------------------------------

    @staticmethod
    def _is_timestamp_suspicious(timestamp_str: str | None) -> bool:
        """Return True if the EXIF timestamp is in the future or unreasonably old."""
        if not timestamp_str:
            return False
        try:
            # EXIF timestamps are typically "YYYY:MM:DD HH:MM:SS"
            dt = datetime.strptime(timestamp_str, "%Y:%m:%d %H:%M:%S")
            now = datetime.now()
            if dt.year > now.year + 1:
                return True
            if dt.year < _MIN_REASONABLE_YEAR:
                return True
            return False
        except (ValueError, TypeError):
            return True
