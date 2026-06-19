"""Pipeline cache key helpers."""

from uuid import UUID


def pipeline_state_key(claim_id: UUID) -> str:
    return f"pipeline:state:{claim_id}"


def pipeline_decision_key(claim_id: UUID) -> str:
    return f"pipeline:decision:{claim_id}"


def pipeline_cancel_key(claim_id: UUID) -> str:
    return f"pipeline:cancel:{claim_id}"
