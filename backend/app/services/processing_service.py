"""Processing service — processes all claims and generates output.csv.

Loads claims from claims.csv, processes each through the full pipeline,
and writes the results to output.csv.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from app.config.dataset_paths import build_dataset_paths
from app.config.settings import Settings
from app.engines.claim_understanding.models import ClaimUnderstandingResult
from app.engines.evidence.models import EvidenceRequirementResult
from app.engines.history.models import UserHistoryResult
from app.engines.integrity.models import ImageIntegrityResult
from app.engines.vision.models import VisionAnalysisResult
from app.evaluation.decision_engine import DecisionEngine
from app.evaluation.models import DecisionInputs, DecisionOutputs
from app.logging import get_logger
from app.models.claim import Claim, ClaimStatus
from app.models.datasets.records import ClaimRecord, OutputRecord
from app.orchestrator.interfaces.claim_processing_orchestrator import IClaimProcessingOrchestrator
from app.orchestrator.pipeline_keys import pipeline_decision_key
from app.services.dataset_loader_service import DatasetLoaderService
from app.services.output_generator import OutputGenerator

logger = get_logger(__name__)


class ProcessingService:
    """Process all claims end-to-end: claims.csv → output.csv."""

    def __init__(
        self,
        orchestrator: IClaimProcessingOrchestrator,
        settings: Settings,
    ) -> None:
        self._orchestrator = orchestrator
        self._settings = settings
        self._dataset_loader = DatasetLoaderService(settings=settings)
        self._output_generator = OutputGenerator(
            output_path=build_dataset_paths(settings).output_path,
        )

    async def process_all(self) -> dict[str, object]:
        """Process every claim in claims.csv and write output.csv.

        Returns a summary dict with claims processed, runtime, and output path.
        """
        started = time.perf_counter()

        load_result = self._dataset_loader.load_claims()
        if not load_result.found:
            raise FileNotFoundError(f"Claims file not found: {load_result.path}")

        claims = load_result.records
        total = len(claims)
        logger.info("Processing %d claims", total)

        output_records: list[OutputRecord] = []
        processed = 0
        errors = 0

        for idx, claim_record in enumerate(claims, 1):
            logger.info(
                "Processing claim %d/%d: user_id=%s",
                idx, total, claim_record.user_id,
            )

            try:
                claim = self._claim_record_to_claim(claim_record)
                decision = await self._orchestrator.process(claim)

                output_record = self._decision_to_output(claim_record, decision)
                output_records.append(output_record)
                processed += 1

                logger.info(
                    "Claim %d/%d processed: user_id=%s status=%s time_ms=%.1f",
                    idx, total, claim_record.user_id,
                    decision.status.value, decision.execution_time_ms,
                )

            except Exception as exc:
                errors += 1
                logger.error(
                    "Failed to process claim %d/%d: user_id=%s error=%s",
                    idx, total, claim_record.user_id, exc,
                )
                output_records.append(self._error_output(claim_record))

            # Delay between claims to respect Gemini free-tier quota
            if idx < total and self._settings.llm_request_delay_seconds > 0:
                logger.info(
                    "Waiting %.1fs before next claim to respect rate limits...",
                    self._settings.llm_request_delay_seconds,
                )
                await asyncio.sleep(self._settings.llm_request_delay_seconds)

        output_path = self._output_generator.generate(output_records)

        elapsed = round((time.perf_counter() - started) * 1000, 2)

        summary = {
            "claims_processed": processed,
            "claims_errors": errors,
            "total_claims": total,
            "runtime_ms": elapsed,
            "output_path": str(output_path),
        }

        logger.info("Processing complete: %s", summary)

        return summary

    async def process_single(self, claim_record: ClaimRecord) -> OutputRecord:
        """Process a single claim and return the output record."""
        claim = self._claim_record_to_claim(claim_record)
        decision = await self._orchestrator.process(claim)
        return self._decision_to_output(claim_record, decision)

    def _claim_record_to_claim(self, record: ClaimRecord) -> Claim:
        """Convert a ClaimRecord to a Claim for the orchestrator.

        Relative image paths are resolved against ``settings.dataset_dir``.
        Fully qualified absolute paths (Linux/macOS and Windows drive paths) are left unchanged.
        """
        dataset_dir = self._settings.dataset_dir.resolve(strict=False)
        resolved = [
            str(p) if Path(p).is_absolute()
            else str((dataset_dir / p).resolve(strict=False))
            for p in record.image_paths
        ]
        return Claim(
            id=__import__("uuid").uuid5(
                __import__("uuid").UUID("00000000-0000-0000-0000-000000000000"),
                record.user_id,
            ),
            policy_number=record.user_id,
            claimant_name=record.user_claim,
            status=ClaimStatus.PENDING,
            image_paths=resolved,
        )

    @staticmethod
    def _decision_to_output(
        record: ClaimRecord,
        decision,
    ) -> OutputRecord:
        """Convert a ClaimDecision to an OutputRecord."""
        outputs = decision.engine_outputs
        if outputs.decision is not None:
            d = outputs.decision
            return OutputRecord(
                user_id=record.user_id,
                evidence_standard_met=d.evidence_standard_met,
                evidence_standard_met_reason=d.evidence_standard_met_reason,
                risk_flags=d.risk_flags,
                issue_type=d.issue_type,
                object_part=d.object_part,
                claim_status=d.claim_status,
                claim_status_justification=d.claim_status_justification,
                supporting_image_ids=d.supporting_image_ids,
                valid_image=d.valid_image,
                severity=d.severity,
            )

        return OutputRecord(user_id=record.user_id)

    @staticmethod
    def _error_output(record: ClaimRecord) -> OutputRecord:
        """Produce a fallback output for a failed claim."""
        return OutputRecord(
            user_id=record.user_id,
            evidence_standard_met="false",
            evidence_standard_met_reason="Processing failed.",
            risk_flags="none",
            issue_type="",
            object_part="",
            claim_status="not_enough_information",
            claim_status_justification="Claim processing failed due to an internal error.",
            supporting_image_ids="",
            valid_image="false",
            severity="unknown",
        )
