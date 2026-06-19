"""Placeholder image analysis engine."""

from app.engines.interfaces.image_analysis import IImageAnalysisEngine, ImageMetadata


class OpenCVImageAnalysisEngine(IImageAnalysisEngine):
    """OpenCV placeholder — implements IImageAnalysisEngine."""

    async def preprocess(self, image_path: str) -> str:
        raise NotImplementedError("Business logic not implemented")

    async def extract_metadata(self, image_path: str) -> ImageMetadata:
        raise NotImplementedError("Business logic not implemented")

    async def validate_image(self, image_path: str) -> bool:
        raise NotImplementedError("Business logic not implemented")
