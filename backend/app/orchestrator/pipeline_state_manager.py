"""Redis-backed pipeline state manager."""

from datetime import datetime
from uuid import UUID

from app.cache.interfaces.cache_service import ICacheService
from app.config.settings import Settings
from app.models.pipeline import (
    PipelineStageName,
    PipelineStageStatus,
    PipelineState,
    StageExecutionRecord,
)
from app.orchestrator.interfaces.pipeline_state_manager import IPipelineStateManager
from app.orchestrator.pipeline_keys import pipeline_cancel_key, pipeline_state_key

PIPELINE_STAGE_ORDER: tuple[PipelineStageName, ...] = (
    PipelineStageName.UNDERSTAND_CLAIM,
    PipelineStageName.ANALYZE_VISION,
    PipelineStageName.CHECK_INTEGRITY,
    PipelineStageName.CHECK_EVIDENCE,
    PipelineStageName.CHECK_HISTORY,
    PipelineStageName.DECIDE,
)


class RedisPipelineStateManager(IPipelineStateManager):
    """Persist pipeline state via the cache service."""

    def __init__(self, cache: ICacheService, settings: Settings) -> None:
        self._cache = cache
        self._ttl = settings.pipeline_cache_ttl_seconds

    async def create(self, claim_id: UUID) -> PipelineState:
        state = PipelineState(
            claim_id=claim_id,
            status=PipelineStageStatus.RUNNING,
            stages=[
                StageExecutionRecord(stage=stage, status=PipelineStageStatus.PENDING)
                for stage in PIPELINE_STAGE_ORDER
            ],
        )
        await self.save(state)
        return state

    async def save(self, state: PipelineState) -> None:
        state.updated_at = datetime.utcnow()
        await self._cache.set(
            pipeline_state_key(state.claim_id),
            state.model_dump(mode="json"),
            ttl_seconds=self._ttl,
        )

    async def load(self, claim_id: UUID) -> PipelineState | None:
        payload = await self._cache.get(pipeline_state_key(claim_id))
        if payload is None:
            return None
        return PipelineState.model_validate(payload)

    async def mark_cancelled(self, claim_id: UUID) -> None:
        await self._cache.set(pipeline_cancel_key(claim_id), True, ttl_seconds=self._ttl)
        state = await self.load(claim_id)
        if state is not None:
            state.cancelled = True
            state.status = PipelineStageStatus.FAILED
            state.updated_at = datetime.utcnow()
            await self.save(state)

    async def is_cancelled(self, claim_id: UUID) -> bool:
        flag = await self._cache.get(pipeline_cancel_key(claim_id))
        return bool(flag)
