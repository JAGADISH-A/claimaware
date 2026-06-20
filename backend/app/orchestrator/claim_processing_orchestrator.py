"""Claim processing orchestrator — coordinates production engines.

Wires the claim understanding, vision analysis, image integrity,
evidence requirement, user history, and decision engines into a
single end-to-end pipeline with retries, caching, and state persistence.
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from uuid import UUID

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings
from app.engines.claim_understanding_engine import LLMClaimUnderstandingEngine
from app.engines.evidence_requirement_engine import EvidenceRequirementEngine
from app.engines.image_integrity_engine import ImageIntegrityEngine
from app.engines.user_history_engine import UserHistoryEngine
from app.engines.vision_analysis_engine import VisionAnalysisEngine
from app.evaluation.decision_engine import DecisionEngine
from app.evaluation.models import DecisionInputs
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
from app.orchestrator.output_aggregator import OutputAggregator
from app.orchestrator.pipeline_keys import pipeline_decision_key
from app.orchestrator.interfaces.output_aggregator import IOutputAggregator
from app.orchestrator.interfaces.pipeline_state_manager import IPipelineStateManager

logger = get_logger(__name__)

StageHandler = Callable[[PipelineContext], Awaitable[None]]


class ClaimProcessingOrchestrator(IClaimProcessingOrchestrator, IVerificationOrchestrator):
    """Coordinates production pipeline stages with retries, state, cache."""

    def __init__(
        self,
        claim_understanding_engine: LLMClaimUnderstandingEngine,
        vision_analysis_engine: VisionAnalysisEngine,
        image_integrity_engine: ImageIntegrityEngine,
        evidence_requirement_engine: EvidenceRequirementEngine,
        user_history_engine: UserHistoryEngine,
        decision_engine: DecisionEngine,
        cache: ICacheService,
        state_manager: IPipelineStateManager,
        output_aggregator: IOutputAggregator,
        settings: Settings,
    ) -> None:
        self._claim_understanding = claim_understanding_engine
        self._vision_analysis = vision_analysis_engine
        self._image_integrity = image_integrity_engine
        self._evidence_requirement = evidence_requirement_engine
        self._user_history = user_history_engine
        self._decision_engine = decision_engine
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
            (PipelineStageName.UNDERSTAND_CLAIM, self._stage_understand_claim),
            (PipelineStageName.ANALYZE_VISION, self._stage_analyze_vision),
            (PipelineStageName.CHECK_INTEGRITY, self._stage_check_integrity),
            (PipelineStageName.CHECK_EVIDENCE, self._stage_check_evidence),
            (PipelineStageName.CHECK_HISTORY, self._stage_check_history),
            (PipelineStageName.DECIDE, self._stage_decide),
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

    # ------------------------------------------------------------------
    # Stage runners with graceful error handling
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Production stage handlers
    # ------------------------------------------------------------------

    async def _stage_understand_claim(self, context: PipelineContext) -> None:
        """Stage 1: Parse user claim text into structured understanding."""
        result = await self._claim_understanding.understand(context.claim.claimant_name)
        context.claim_understanding = result
        context.claim_object = context.claim.claimant_name

    async def _stage_analyze_vision(self, context: PipelineContext) -> None:
        """Stage 2: Analyse images for damage via VLM."""
        claim_summary = context.claim_understanding.normalized_claim
        result = await self._vision_analysis.analyse_with_claim(
            context.claim.image_paths,
            claim_summary=claim_summary,
        )
        context.vision_analysis = result

    async def _stage_check_integrity(self, context: PipelineContext) -> None:
        """Stage 3: Run quality, validation, EXIF, and manipulation checks."""
        result = await self._image_integrity.verify(
            context.claim.image_paths,
            expected_object=context.claim_object,
            expected_part=context.claim_understanding.claimed_part.value,
        )
        context.image_integrity = result

    async def _stage_check_evidence(self, context: PipelineContext) -> None:
        """Stage 4: Match claim against evidence requirements."""
        result = await self._evidence_requirement.evaluate(
            claim_object=context.claim_object,
            issue_type=context.claim_understanding.damage_type.value,
            image_paths=context.claim.image_paths,
        )
        context.evidence_requirement = result

    async def _stage_check_history(self, context: PipelineContext) -> None:
        """Stage 5: Assess user history for risk flags."""
        result = await self._user_history.assess(user_id=context.claim.policy_number)
        context.user_history = result

    async def _stage_decide(self, context: PipelineContext) -> None:
        """Stage 6: Run deterministic decision engine."""
        inputs = DecisionInputs(
            user_id=context.claim.policy_number,
            claim_object=context.claim_object,
            claim_text=context.claim_understanding.raw_input,
            claim_understanding=context.claim_understanding,
            vision_analysis=context.vision_analysis,
            image_integrity=context.image_integrity,
            evidence_requirement=context.evidence_requirement,
            user_history=context.user_history,
            image_paths=context.claim.image_paths,
        )
        decision = await self._decision_engine.evaluate(inputs)
        context.decision = decision

        from app.models.claim import VerificationResult
        context.verification_result = VerificationResult(
            is_valid=decision.claim_status == "supported",
            confidence=1.0 if decision.claim_status == "supported" else 0.5 if decision.claim_status == "contradicted" else 0.3,
            flags=[decision.risk_flags] if decision.risk_flags != "none" else [],
        )

    # ------------------------------------------------------------------
    # Cache + state helpers
    # ------------------------------------------------------------------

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
