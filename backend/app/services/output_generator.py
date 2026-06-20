"""Output generator — writes competition-compliant output.csv.

Generates output.csv matching the competition schema exactly with
correct column ordering, no additional columns, and safe overwrites.
"""

from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path

from app.logging import get_logger
from app.models.datasets.records import OutputRecord

logger = get_logger(__name__)

# Competition column ordering — must match output.csv exactly
OUTPUT_COLUMNS: list[str] = [
    "user_id",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


class OutputGenerator:
    """Writes OutputRecord rows to a competition-compliant output.csv."""

    def __init__(self, output_path: Path) -> None:
        self._output_path = output_path

    def generate(self, records: list[OutputRecord]) -> Path:
        """Write all records to output.csv.

        Validates each record, writes to a temp file first, then
        atomically replaces the target to prevent partial writes.

        Returns the path to the written file.
        """
        for record in records:
            record.model_validate(record.model_dump())

        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(
            dir=self._output_path.parent,
            suffix=".tmp",
            prefix="output_",
        )

        try:
            with open(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=OUTPUT_COLUMNS,
                    quoting=csv.QUOTE_ALL,
                )
                writer.writeheader()

                for record in records:
                    row = record.model_dump()
                    writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})

            Path(tmp_path).replace(self._output_path)

            logger.info(
                "Output CSV written: path=%s rows=%d",
                self._output_path,
                len(records),
            )

            return self._output_path

        except Exception:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    def read(self) -> list[OutputRecord]:
        """Read existing output.csv and return validated records."""
        if not self._output_path.exists():
            return []

        records: list[OutputRecord] = []
        with open(self._output_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    records.append(OutputRecord.model_validate(row))
                except Exception as exc:
                    logger.warning("Skipping invalid output row: %s", exc)

        return records
