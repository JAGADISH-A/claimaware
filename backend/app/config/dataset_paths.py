"""Configurable paths for dataset CSV files."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from app.config.settings import Settings


class DatasetPathConfig(BaseModel):
    """Resolved filesystem paths for all competition dataset files.

    All five files are required: claims.csv, sample_claims.csv,
    output.csv, user_history.csv, evidence_requirements.csv.
    """

    data_dir: Path
    claims_path: Path
    sample_claims_path: Path
    output_path: Path
    user_history_path: Path
    evidence_requirements_path: Path


def build_dataset_paths(settings: Settings) -> DatasetPathConfig:
    """Build dataset paths from application settings."""
    data_dir = settings.dataset_dir.resolve()

    return DatasetPathConfig(
        data_dir=data_dir,
        claims_path=data_dir / settings.claims_filename,
        sample_claims_path=data_dir / settings.sample_claims_filename,
        output_path=data_dir / settings.output_filename,
        user_history_path=data_dir / settings.user_history_filename,
        evidence_requirements_path=data_dir / settings.evidence_requirements_filename,
    )
