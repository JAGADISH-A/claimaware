"""Tests for the output generator service."""

import csv
import tempfile
from pathlib import Path

import pytest

from app.models.datasets.records import OutputRecord
from app.services.output_generator import OutputGenerator, OUTPUT_COLUMNS


@pytest.fixture
def output_path(tmp_path: Path) -> Path:
    return tmp_path / "output.csv"


@pytest.fixture
def generator(output_path: Path) -> OutputGenerator:
    return OutputGenerator(output_path=output_path)


def test_generate_writes_csv(generator: OutputGenerator, output_path: Path):
    records = [
        OutputRecord(
            user_id="U1",
            evidence_standard_met="true",
            evidence_standard_met_reason="Met.",
            risk_flags="none",
            issue_type="crack",
            object_part="screen",
            claim_status="supported",
            claim_status_justification="Damage confirmed.",
            supporting_image_ids="img1.jpg",
            valid_image="true",
            severity="medium",
        ),
    ]

    result_path = generator.generate(records)

    assert result_path.exists()
    assert result_path == output_path

    with open(result_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["user_id"] == "U1"
    assert rows[0]["claim_status"] == "supported"


def test_generate_correct_column_ordering(generator: OutputGenerator, output_path: Path):
    records = [OutputRecord(user_id="U1")]

    generator.generate(records)

    with open(output_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == OUTPUT_COLUMNS


def test_generate_empty_records(generator: OutputGenerator, output_path: Path):
    result_path = generator.generate([])

    assert result_path.exists()

    with open(result_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 0


def test_generate_overwrites_safely(generator: OutputGenerator, output_path: Path):
    records1 = [OutputRecord(user_id="U1", claim_status="supported")]
    records2 = [OutputRecord(user_id="U2", claim_status="contradicted")]

    generator.generate(records1)
    generator.generate(records2)

    with open(output_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["user_id"] == "U2"


def test_generate_multiple_records(generator: OutputGenerator, output_path: Path):
    records = [
        OutputRecord(user_id="U1", claim_status="supported"),
        OutputRecord(user_id="U2", claim_status="contradicted"),
        OutputRecord(user_id="U3", claim_status="not_enough_information"),
    ]

    generator.generate(records)

    with open(output_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 3
    assert [r["user_id"] for r in rows] == ["U1", "U2", "U3"]


def test_read_existing_output(generator: OutputGenerator, output_path: Path):
    records = [
        OutputRecord(user_id="U1", claim_status="supported", severity="high"),
        OutputRecord(user_id="U2", claim_status="contradicted"),
    ]
    generator.generate(records)

    read_back = generator.read()

    assert len(read_back) == 2
    assert read_back[0].user_id == "U1"
    assert read_back[0].claim_status == "supported"
    assert read_back[0].severity == "high"


def test_read_nonexistent_file(tmp_path: Path):
    gen = OutputGenerator(output_path=tmp_path / "missing.csv")
    assert gen.read() == []


def test_no_additional_columns(generator: OutputGenerator, output_path: Path):
    records = [OutputRecord(user_id="U1")]
    generator.generate(records)

    with open(output_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames

    assert set(header) == set(OUTPUT_COLUMNS)
