"""Pipeline-specific exceptions."""

from app.models.pipeline import PipelineStageName


class PipelineError(Exception):
    """Base exception for pipeline coordination failures."""


class PipelineCancelledError(PipelineError):
    """Raised when pipeline execution is cancelled."""


class PipelineStageError(PipelineError):
    """Raised when a pipeline stage fails after all retry attempts."""

    def __init__(self, stage: PipelineStageName, message: str, attempts: int) -> None:
        self.stage = stage
        self.attempts = attempts
        super().__init__(f"Stage '{stage.value}' failed after {attempts} attempt(s): {message}")
