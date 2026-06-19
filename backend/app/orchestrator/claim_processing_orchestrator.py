"""Claim processing orchestrator — coordinates engines without business rules."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from uuid import UUID

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings
from app.engines.interfaces.damage_detection import IDamageDetectionEngine
from app.engines.interfaces.image_analysis import IImageAnalysisEngine
from app.evaluation.interfaces.claim_evaluator import IClaimEvaluator
from app.logging import get_logger
from app.models.claim import Claim
from app.models.pipeline import (
    ClaimDecision,
    ClaimDecisionStatus,
    PipelineContext,
    PipelineStageName,
    PipelineStageStatus,
    PipelineState,
    StageExecutionRecord,
)
from app.orchestrator.exceptions import PipelineCancelledError, PipelineStageError
from app.orchestrator.interfaces.claim_processing_orchestrator import IClaimProcessingOrchestrator
from app.orchestrator.interfaces.verification_orchestrator import IVerificationOrchestrator
from app.orchestrator.interfaces.output_aggregator import IOutputAggregator
from app.orchestrator.interfaces.pipeline_state_manager import IPipelineStateManager
from app.orchestrator.pipeline_keys import pipeline_decision_key

logger = get_logger(__name__)

StageHandler = Callable[[PipelineContext], Awaitable[None]]


class ClaimProcessingOrchestrator(IClaimProcessingOrchestrator, IVerificationOrchestrator):
    """Coordinates pipeline stages, retries, state, cache, and output aggregation."""

    def __init__(
        self,
        image_engine: IImageAnalysisEngine,
        damage_engine: IDamageDetectionEngine,
        evaluator: IClaimEvaluator,
        cache: ICacheService,
        state_manager: IPipelineStateManager,
        output_aggregator: IOutputAggregator,
        settings: Settings,
    ) -> None:
        self._image_engine = image_engine
        self._damage_engine = damage_engine
        self._evaluator = evaluator
        self._cache = cache
        self._state_manager = state_manager
        self._output_aggregator = output_aggregator
        self._max_retries = settings.pipeline_max_retries
        self._retry_delay = settings.pipeline_retry_delay_seconds
        self._cache_ttl = settings.pipeline_cache_ttl_seconds

    async def process(self, claim: Claim) -> ClaimDecision:
        started = time.perf_counter()

        cached_decision = await self._load_cached_decision(claim.id)
        if cached_decision is not None:
            self._log_event(
                "pipeline_cache_hit",
                claim_id=claim.id,
                execution_time_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return cached_decision

        pipeline_state = await self._state_manager.create(claim.id)
        context = PipelineContext(claim=claim)

        self._log_event(
            "pipeline_started",
            claim_id=claim.id,
            stage_count=len(pipeline_state.stages),
        )

        stage_handlers: list[tuple[PipelineStageName, StageHandler]] = [
            (PipelineStageName.VALIDATE_IMAGES, self._stage_validate_images),
            (PipelineStageName.PREPROCESS_IMAGES, self._stage_preprocess_images),
            (PipelineStageName.EXTRACT_METADATA, self._stage_extract_metadata),
            (PipelineStageName.DETECT_DAMAGE, self._stage_detect_damage),
            (PipelineStageName.EVALUATE_CLAIM, self._stage_evaluate_claim),
        ]

        error_message: str | None = None

        try:
            for stage_name, handler in stage_handlers:
                await self._ensure_not_cancelled(claim.id, pipeline_state)
                await self._run_stage(stage_name, handler, context, claim, pipeline_state)

            pipeline_state.status = PipelineStageStatus.COMPLETED
            pipeline_state.completed_at = datetime.utcnow()
            await self._sync_and_save_state(pipeline_state)

        except PipelineCancelledError as exc:
            error_message = str(exc)
            pipeline_state.status = PipelineStageStatus.FAILED
            pipeline_state.cancelled = True
            await self._sync_and_save_state(pipeline_state)
            self._log_event("pipeline_cancelled", claim_id=claim.id, error=error_message)

        except PipelineStageError as exc:
            error_message = str(exc)
            pipeline_state.status = PipelineStageStatus.FAILED
            await self._sync_and_save_state(pipeline_state)
            self._log_event(
                "pipeline_failed",
                claim_id=claim.id,
                stage=exc.stage.value,
                attempts=exc.attempts,
                error=error_message,
            )

        execution_time_ms = round((time.perf_counter() - started) * 1000, 2)
        decision = self._output_aggregator.aggregate(
            claim=claim,
            context=context,
            pipeline_state=pipeline_state,
            execution_time_ms=execution_time_ms,
            error=error_message,
        )

        if decision.success:
            await self._cache.set(
                pipeline_decision_key(claim.id),
                decision.model_dump(mode="json"),
                ttl_seconds=self._cache_ttl,
            )
            self._log_event(
                "pipeline_completed",
                claim_id=claim.id,
                execution_time_ms=execution_time_ms,
            )
        else:
            self._log_event(
                "pipeline_completed_with_errors",
                claim_id=claim.id,
                execution_time_ms=execution_time_ms,
                error=error_message,
            )

        return decision

    async def get_state(self, claim_id: UUID) -> PipelineState | None:
        return await self._state_manager.load(claim_id)

    async def execute(self, claim: Claim) -> ClaimDecision:
        """Backward-compatible alias for process()."""
        return await self.process(claim)

    async def get_pipeline_state(self, claim_id: UUID) -> PipelineState | None:
        """Backward-compatible alias for get_state()."""
        return await self.get_state(claim_id)

    async def cancel(self, claim_id: UUID) -> bool:
        await self._state_manager.mark_cancelled(claim_id)
        self._log_event("pipeline_cancel_requested", claim_id=claim_id)
        return True

    async def _run_stage(
        self,
        stage_name: PipelineStageName,
        handler: StageHandler,
        context: PipelineContext,
        claim: Claim,
        pipeline_state: PipelineState,
    ) -> None:
        record = self._get_stage_record(pipeline_state, stage_name)
        record.status = PipelineStageStatus.RUNNING
        pipeline_state.current_stage = stage_name
        await self._sync_and_save_state(pipeline_state)

        last_error: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            record.attempt_count = attempt
            record.started_at = record.started_at or datetime.utcnow()
            stage_started = time.perf_counter()

            try:
                await handler(context)
                record.status = PipelineStageStatus.COMPLETED
                record.completed_at = datetime.utcnow()
                record.duration_ms = round((time.perf_counter() - stage_started) * 1000, 2)
                record.error = None
                await self._sync_and_save_state(pipeline_state)

                self._log_event(
                    "pipeline_stage_completed",
                    claim_id=claim.id,
                    stage=stage_name.value,
                    attempt=attempt,
                    duration_ms=record.duration_ms,
                )
                return

            except PipelineCancelledError:
                record.status = PipelineStageStatus.FAILED
                record.error = "Pipeline cancelled"
                pipeline_state.cancelled = True
                await self._sync_and_save_state(pipeline_state)
                raise

            except Exception as exc:
                last_error = exc
                record.error = str(exc)
                self._log_event(
                    "pipeline_stage_failed",
                    claim_id=claim.id,
                    stage=stage_name.value,
                    attempt=attempt,
                    error=str(exc),
                )

                if attempt < self._max_retries:
                    await asyncio.sleep(self._retry_delay)
                    self._log_event(
                        "pipeline_stage_retry",
                        claim_id=claim.id,
                        stage=stage_name.value,
                        attempt=attempt + 1,
                    )

        record.status = PipelineStageStatus.FAILED
        record.completed_at = datetime.utcnow()
        await self._sync_and_save_state(pipeline_state)
        raise PipelineStageError(
            stage=stage_name,
            message=str(last_error),
            attempts=self._max_retries,
        )

    async def _stage_validate_images(self, context: PipelineContext) -> None:
        validated: list[str] = []
        for image_path in context.claim.image_paths:
            is_valid = await self._image_engine.validate_image(image_path)
            if is_valid:
                validated.append(image_path)
        context.validated_paths = validated

    async def _stage_preprocess_images(self, context: PipelineContext) -> None:
        processed: list[str] = []
        for image_path in context.validated_paths:
            processed_path = await self._image_engine.preprocess(image_path)
            processed.append(processed_path)
        context.processed_paths = processed

    async def _stage_extract_metadata(self, context: PipelineContext) -> None:
        metadata = []
        for image_path in context.processed_paths:
            metadata.append(await self._image_engine.extract_metadata(image_path))
        context.image_metadata = metadata

    async def _stage_detect_damage(self, context: PipelineContext) -> None:
        context.damage_assessments = await self._damage_engine.batch_detect(context.processed_paths)

    async def _stage_evaluate_claim(self, context: PipelineContext) -> None:
        claim_for_eval = context.claim.model_copy(update={"image_paths": context.processed_paths})
        context.verification_result = await self._evaluator.evaluate(
            claim_for_eval,
            context.damage_assessments,
        )

    async def _load_cached_decision(self, claim_id: UUID) -> ClaimDecision | None:
        payload = await self._cache.get(pipeline_decision_key(claim_id))
        if payload is None:
            return None
        decision = ClaimDecision.model_validate(payload)
        return decision.model_copy(
            update={"from_cache": True, "status": ClaimDecisionStatus.CACHED},
        )

    async def _ensure_not_cancelled(self, claim_id: UUID, pipeline_state: PipelineState) -> None:
        if await self._state_manager.is_cancelled(claim_id):
            pipeline_state.cancelled = True
            raise PipelineCancelledError(f"Pipeline cancelled for claim {claim_id}")

    async def _sync_and_save_state(self, pipeline_state: PipelineState) -> None:
        if await self._state_manager.is_cancelled(pipeline_state.claim_id):
            pipeline_state.cancelled = True
        await self._state_manager.save(pipeline_state)

    @staticmethod
    def _get_stage_record(
        pipeline_state: PipelineState,
        stage_name: PipelineStageName,
    ) -> StageExecutionRecord:
        for record in pipeline_state.stages:
            if record.stage == stage_name:
                return record
        raise ValueError(f"Stage record not found: {stage_name.value}")

    @staticmethod
    def _log_event(event: str, **fields: object) -> None:
        payload = {"event": event, **fields}
        logger.info(json.dumps(payload, default=str))
