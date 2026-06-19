"""Pandas-based CSV dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

from app.config.dataset_paths import build_dataset_paths
from app.config.settings import Settings
from app.logging import get_logger
from app.models.datasets.load_result import DatasetBundle, DatasetLoadResult
from app.models.datasets.records import (
    ClaimRecord,
    EvidenceRequirementRecord,
    OutputRecord,
    SampleClaimRecord,
    UserHistoryRecord,
)
from app.services.interfaces.dataset_loader_service import IDatasetLoaderService

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class DatasetLoaderService(IDatasetLoaderService):
    """Load competition CSV datasets using Pandas and validate with Pydantic.

    All five files are required: claims.csv, sample_claims.csv,
    output.csv, user_history.csv, evidence_requirements.csv.
    Raises ``FileNotFoundError`` via ``load_all`` if any is missing.
    """

    def __init__(self, settings: Settings) -> None:
        self._paths = build_dataset_paths(settings)

    # ------------------------------------------------------------------
    # Public loaders
    # ------------------------------------------------------------------

    def load_claims(self) -> DatasetLoadResult[ClaimRecord]:
        return self._load_csv(self._paths.claims_path, ClaimRecord)

    def load_sample_claims(self) -> DatasetLoadResult[SampleClaimRecord]:
        return self._load_csv(self._paths.sample_claims_path, SampleClaimRecord)

    def load_output(self) -> DatasetLoadResult[OutputRecord]:
        return self._load_csv(self._paths.output_path, OutputRecord)

    def load_user_history(self) -> DatasetLoadResult[UserHistoryRecord]:
        return self._load_csv(self._paths.user_history_path, UserHistoryRecord)

    def load_evidence_requirements(self) -> DatasetLoadResult[EvidenceRequirementRecord]:
        return self._load_csv(self._paths.evidence_requirements_path, EvidenceRequirementRecord)

    def load_all(self) -> DatasetBundle:
        """Load all five required competition datasets.

        Raises ``FileNotFoundError`` if any required file is missing.
        """
        claims = self.load_claims()
        sample_claims = self.load_sample_claims()
        output = self.load_output()
        user_history = self.load_user_history()
        evidence_requirements = self.load_evidence_requirements()

        missing = [
            result.path
            for result in (claims, sample_claims, output, user_history, evidence_requirements)
            if not result.found
        ]
        if missing:
            raise FileNotFoundError(
                f"Required competition dataset(s) not found: {', '.join(str(p) for p in missing)}"
            )

        return DatasetBundle(
            claims=claims,
            sample_claims=sample_claims,
            output=output,
            user_history=user_history,
            evidence_requirements=evidence_requirements,
        )

    # ------------------------------------------------------------------
    # Internal CSV reader
    # ------------------------------------------------------------------

    def _load_csv(self, path: Path, model: type[T]) -> DatasetLoadResult[T]:
        if not path.exists():
            message = f"Dataset file not found: {path}"
            logger.warning(message)
            return DatasetLoadResult(records=[], found=False, path=path, message=message)

        if not path.is_file():
            message = f"Dataset path is not a file: {path}"
            logger.warning(message)
            return DatasetLoadResult(records=[], found=False, path=path, message=message)

        try:
            dataframe = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            logger.warning("Dataset file is empty: %s", path)
            return DatasetLoadResult(records=[], found=True, path=path)
        except Exception as exc:
            message = f"Failed to read dataset {path}: {exc}"
            logger.error(message)
            return DatasetLoadResult(records=[], found=True, path=path, message=message)

        if dataframe.empty:
            return DatasetLoadResult(records=[], found=True, path=path)

        records, skipped_rows = self._parse_rows(dataframe, model, path)
        return DatasetLoadResult(
            records=records,
            found=True,
            path=path,
            skipped_rows=skipped_rows,
        )

    def _parse_rows(
        self,
        dataframe: pd.DataFrame,
        model: type[T],
        path: Path,
    ) -> tuple[list[T], int]:
        records: list[T] = []
        skipped_rows = 0

        normalized = dataframe.where(pd.notnull(dataframe), None)
        for row_index, row in normalized.iterrows():
            payload = {
                str(column): self._normalize_cell(value)
                for column, value in row.to_dict().items()
            }
            try:
                records.append(model.model_validate(payload))
            except ValidationError as exc:
                skipped_rows += 1
                logger.warning(
                    "Skipping invalid row %s in %s: %s",
                    row_index,
                    path,
                    exc.error_count(),
                )

        return records, skipped_rows

    @staticmethod
    def _normalize_cell(value: object) -> object:
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, AttributeError):
                return value
        return value
