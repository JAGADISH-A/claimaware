"""Tests for the evaluation pipeline service."""

import asyncio
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.models.datasets.records import OutputRecord
from app.services.evaluation_service import EvaluationPipeline


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointing to test fixture data."""
    fixture_dir = Path(__file__).parent / "fixtures" / "data"
    return Settings(dataset_dir=fixture_dir)


def test_evaluate_computes_accuracy(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)
    metrics = asyncio.run(pipeline.run())

    assert "accuracy" in metrics
    assert "total_samples" in metrics
    assert "confusion_matrix" in metrics
    assert metrics["total_samples"] == 2


def test_evaluate_confusion_matrix(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)
    metrics = asyncio.run(pipeline.run())

    cm = metrics["confusion_matrix"]
    assert isinstance(cm, dict)
    for gt_status, preds in cm.items():
        assert isinstance(preds, dict)


def test_evaluate_operational_metrics(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)
    metrics = asyncio.run(pipeline.run())

    assert "processed_images" in metrics
    assert "model_calls" in metrics
    assert "token_estimate" in metrics
    assert "estimated_api_cost_usd" in metrics
    assert "evaluation_runtime_ms" in metrics
    assert metrics["evaluation_runtime_ms"] >= 0


def test_evaluate_generates_report(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)
    metrics = asyncio.run(pipeline.run())

    report_path = Path(metrics["report_path"])
    assert report_path.exists()
    assert report_path.name == "evaluation_report.md"

    content = report_path.read_text(encoding="utf-8")
    assert "# Evaluation Report" in content
    assert "Accuracy" in content
    assert "Confusion Matrix" in content


def test_evaluate_with_external_predictions(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)

    predictions = [
        OutputRecord(
            user_id="SMP-001",
            claim_status="supported",
            evidence_standard_met="true",
        ),
        OutputRecord(
            user_id="SMP-002",
            claim_status="supported",
            evidence_standard_met="true",
        ),
    ]

    metrics = asyncio.run(pipeline.run(output_records=predictions))
    assert metrics["accuracy"] == 1.0


def test_evaluate_with_wrong_predictions(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)

    predictions = [
        OutputRecord(
            user_id="SMP-001",
            claim_status="contradicted",
        ),
        OutputRecord(
            user_id="SMP-002",
            claim_status="contradicted",
        ),
    ]

    metrics = asyncio.run(pipeline.run(output_records=predictions))
    assert metrics["accuracy"] == 0.0


def test_evaluate_report_content(settings: Settings):
    pipeline = EvaluationPipeline(settings=settings)
    metrics = asyncio.run(pipeline.run())

    report_path = Path(metrics["report_path"])
    content = report_path.read_text(encoding="utf-8")

    assert "Total Samples" in content
    assert "Correct Predictions" in content
    assert "Processed Images" in content
    assert "Model Calls" in content
    assert "Estimated API Cost" in content
