"""Perceptual image hashing for duplicate detection.

Implements a simple average-hash algorithm using only OpenCV and NumPy
so no additional dependencies are required.  The hash is robust against
minor rescaling, compression, and brightness shifts.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.engines.integrity.models import DuplicateCheckResult, RiskIndicator
from app.logging import get_logger

logger = get_logger(__name__)

HASH_SIZE: int = 8


class PerceptualHasher:
    """Computes perceptual hashes and groups duplicate images."""

    def __init__(self, hash_size: int = HASH_SIZE, hamming_threshold: int = 5) -> None:
        self._hash_size = hash_size
        self._hamming_threshold = hamming_threshold

    def check_duplicates(self, image_paths: list[str]) -> DuplicateCheckResult:
        """Hash all images and return groups of duplicates."""
        if not image_paths:
            return DuplicateCheckResult()

        hashes: dict[str, str] = {}
        for path in image_paths:
            try:
                hashes[path] = self._average_hash(path)
            except Exception:
                logger.warning("Failed to hash image: %s", path)
                hashes[path] = ""

        duplicate_groups = self._find_duplicate_groups(hashes)

        risks: list[RiskIndicator] = []
        if duplicate_groups:
            risks.append(RiskIndicator.NON_ORIGINAL_IMAGE)

        logger.info(
            "Duplicate check: %d images, %d duplicate groups",
            len(image_paths),
            len(duplicate_groups),
        )

        return DuplicateCheckResult(
            hash_algorithm="average",
            image_hashes=hashes,
            duplicate_groups=duplicate_groups,
            duplicate_risk_indicators=risks,
        )

    def _average_hash(self, path: str) -> str:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        resized = cv2.resize(img, (self._hash_size, self._hash_size), interpolation=cv2.INTER_AREA)
        mean_val = float(np.mean(resized))
        bits = (resized > mean_val).flatten()
        return self._bits_to_hex(bits)

    def _find_duplicate_groups(self, hashes: dict[str, str]) -> list[list[str]]:
        paths = [p for p, h in hashes.items() if h]
        union_find: dict[str, str] = {p: p for p in paths}

        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                a, b = paths[i], paths[j]
                if self._hamming_distance(hashes[a], hashes[b]) <= self._hamming_threshold:
                    root_a = self._find_root(union_find, a)
                    root_b = self._find_root(union_find, b)
                    if root_a != root_b:
                        union_find[root_b] = root_a

        groups_map: dict[str, list[str]] = {}
        for p in paths:
            root = self._find_root(union_find, p)
            groups_map.setdefault(root, []).append(p)

        return [g for g in groups_map.values() if len(g) > 1]

    @staticmethod
    def _hamming_distance(hex_a: str, hex_b: str) -> int:
        if len(hex_a) != len(hex_b):
            return max(len(hex_a), len(hex_b)) * 4
        int_a = int(hex_a, 16)
        int_b = int(hex_b, 16)
        return bin(int_a ^ int_b).count("1")

    @staticmethod
    def _find_root(union_find: dict[str, str], node: str) -> str:
        current = node
        while union_find[current] != current:
            union_find[current] = union_find[union_find[current]]
            current = union_find[current]
        return current

    @staticmethod
    def _bits_to_hex(bits: np.ndarray) -> str:
        integer = 0
        for bit in bits:
            integer = (integer << 1) | int(bit)
        return format(integer, f"0{len(bits) // 4}x")
