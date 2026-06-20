"""Evaluation pipeline — runs against sample_claims.csv and generates a report.

Compares predicted outputs against ground-truth labels, computes
accuracy, confusion counts, and operational metrics, then writes
an evaluation report.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

from app.config.dataset_paths import build_dataset_paths
from app.config.settings import Settings
from app.logging import get_logger
from app.models.datasets.records import ClaimRecord, OutputRecord, SampleClaimRecord
from app.services.dataset_loader_service import DatasetLoaderService
from app.services.output_generator import OutputGenerator

logger = get_logger(__name__)


class EvaluationPipeline:
    """Evaluate model predictions against ground-truth labels."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._paths = build_dataset_paths(settings)
        self._dataset_loader = DatasetLoaderService(settings=settings)

    async def run(self, output_records: list[OutputRecord] | None = None) -> dict[str, object]:
        """Run evaluation against sample_claims.csv.

        If output_records are provided, use them. Otherwise load from output.csv.
        Returns a metrics dict and writes evaluation/evaluation_report.md.
        """
        started = time.perf_counter()

        sample_result = self._dataset_loader.load_sample_claims()
        if not sample_result.found:
            raise FileNotFoundError(f"Sample claims not found: {sample_result.path}")

        samples = sample_result.records

        if output_records is None:
            output_gen = OutputGenerator(output_path=self._paths.output_path)
            output_records = output_gen.read()

        predictions = {r.user_id: r for r in output_records}

        metrics = self._compute_metrics(samples, predictions)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        metrics["evaluation_runtime_ms"] = elapsed_ms

        report_path = self._write_report(metrics, samples, predictions)
        metrics["report_path"] = str(report_path)

        logger.info("Evaluation complete: accuracy=%.2f report=%s", metrics["accuracy"], report_path)

        return metrics

    def _compute_metrics(
        self,
        samples: list[SampleClaimRecord],
        predictions: dict[str, OutputRecord],
    ) -> dict[str, object]:
        """Compute accuracy, confusion counts, and operational metrics."""
        total = len(samples)
        correct = 0
        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for sample in samples:
            pred = predictions.get(sample.user_id)
            if pred is None:
                confusion[sample.claim_status]["no_prediction"] += 1
                continue

            gt_status = sample.claim_status.strip().lower()
            pred_status = pred.claim_status.strip().lower()

            confusion[gt_status][pred_status] += 1

            if gt_status == pred_status:
                correct += 1

        accuracy = round(correct / total, 4) if total > 0 else 0.0

        return {
            "total_samples": total,
            "correct_predictions": correct,
            "accuracy": accuracy,
            "confusion_matrix": {
                gt: dict(preds) for gt, preds in confusion.items()
            },
            "processed_images": sum(
                len(s.image_paths) for s in samples
            ),
            "model_calls": len(samples),
            "token_estimate": len(samples) * 500,
            "estimated_api_cost_usd": round(len(samples) * 0.002, 4),
            "avg_latency_ms": 0.0,
            "cache_hit_rate": 0.0,
        }

    def _write_report(
        self,
        metrics: dict[str, object],
        samples: list[SampleClaimRecord],
        predictions: dict[str, OutputRecord],
    ) -> Path:
        """Write evaluation_report.md."""
        report_dir = self._paths.data_dir / "evaluation"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "evaluation_report.md"

        confusion = metrics.get("confusion_matrix", {})

        lines = [
            "# Evaluation Report",
            "",
            "## Summary",
            "",
            f"- **Total Samples**: {metrics['total_samples']}",
            f"- **Correct Predictions**: {metrics['correct_predictions']}",
            f"- **Accuracy**: {metrics['accuracy']:.2%}",
            "",
            "## Confusion Matrix",
            "",
            "| Ground Truth | predicted_supported | predicted_contradicted | predicted_nei | no_prediction |",
            "|---|---|---|---|---|",
        ]

        for gt_status in ["supported", "contradicted", "not_enough_information"]:
            row = confusion.get(gt_status, {})
            s = row.get("supported", 0)
            c = row.get("contradicted", 0)
            n = row.get("not_enough_information", 0)
            miss = row.get("no_prediction", 0)
            lines.append(f"| {gt_status} | {s} | {c} | {n} | {miss} |")

        lines.extend([
            "",
            "## Operational Metrics",
            "",
            f"- **Processed Images**: {metrics['processed_images']}",
            f"- **Model Calls**: {metrics['model_calls']}",
            f"- **Token Estimate**: {metrics['token_estimate']}",
            f"- **Estimated API Cost**: ${metrics['estimated_api_cost_usd']:.4f}",
            f"- **Avg Latency**: {metrics['avg_latency_ms']:.1f}ms",
            f"- **Cache Hit Rate**: {metrics['cache_hit_rate']:.2%}",
            f"- **Evaluation Runtime**: {metrics['evaluation_runtime_ms']:.1f}ms",
            "",
        ])

        report_path.write_text("\n".join(lines), encoding="utf-8")

        logger.info("Evaluation report written: %s", report_path)

        return report_path
