"""Image analysis engine interface."""

from abc import ABC, abstractmethod

from pydantic import BaseModel


class ImageMetadata(BaseModel):
    """Placeholder for extracted image metadata."""

    width: int = 0
    height: int = 0
    format: str = ""
    is_valid: bool = False


class IImageAnalysisEngine(ABC):
    """Contract for image preprocessing and metadata extraction."""

    @abstractmethod
    async def preprocess(self, image_path: str) -> str:
        """Preprocess an image and return processed path."""
        ...

    @abstractmethod
    async def extract_metadata(self, image_path: str) -> ImageMetadata:
        """Extract metadata from an image."""
        ...

    @abstractmethod
    async def validate_image(self, image_path: str) -> bool:
        """Validate image integrity and format."""
        ...
