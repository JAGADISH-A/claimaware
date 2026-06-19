"""User history engine — generates contextual risk flags from claimant history.

Loads records from ``user_history.csv`` via the dataset loader service
and produces risk indicators.  The engine never overrides image evidence;
its flags are purely supplementary context for downstream review.
"""

from __future__ import annotations

from app.engines.history.models import (
    HistoryRiskFlag,
    UserProfile,
    UserHistoryResult,
)
from app.engines.interfaces.user_history import IUserHistoryEngine
from app.logging import get_logger
from app.models.datasets.records import UserHistoryRecord
from app.services.interfaces.dataset_loader_service import IDatasetLoaderService

logger = get_logger(__name__)


class UserHistoryEngine(IUserHistoryEngine):
    """Evaluates user history and emits contextual risk flags.

    The engine is stateless — history records are loaded fresh per call
    via the injected ``IDatasetLoaderService``.
    """

    def __init__(self, dataset_loader: IDatasetLoaderService) -> None:
        self._dataset_loader = dataset_loader

    async def assess(self, user_id: str = "") -> UserHistoryResult:
        record = self._lookup(user_id)

        if record is None:
            logger.info("No history found: user_id=%s", user_id)
            return UserHistoryResult(
                user_id=user_id,
                profile_found=False,
                risk_flags=[HistoryRiskFlag.NO_HISTORY, HistoryRiskFlag.MANUAL_REVIEW_REQUIRED],
                manual_review_required=True,
                summary="No user history record found. Manual review recommended.",
            )

        profile = self._build_profile(record)
        flags = self._evaluate_flags(record)
        risk_score = self._compute_risk_score(flags)
        manual_review = len(flags) > 0
        summary = self._build_summary(flags, record)

        logger.info(
            "History assessed: user_id=%s flags=%s risk=%.2f",
            record.user_id,
            [f.value for f in flags],
            risk_score,
        )

        return UserHistoryResult(
            user_id=record.user_id,
            profile_found=True,
            user_history_risk=risk_score,
            risk_flags=flags,
            manual_review_required=manual_review,
            profile=profile,
            summary=summary,
        )

    async def get_profile(self, user_id: str = "") -> dict[str, object] | None:
        record = self._lookup(user_id)
        if record is None:
            return None
        return {
            "user_id": record.user_id,
            "past_claim_count": record.past_claim_count,
            "accept_claim": record.accept_claim,
            "manual_review_claim": record.manual_review_claim,
            "rejected_claim": record.rejected_claim,
            "last_90_days_claim_count": record.last_90_days_claim_count,
            "history_flags": record.history_flags,
            "history_summary": record.history_summary,
        }

    # ------------------------------------------------------------------
    # Record lookup
    # ------------------------------------------------------------------

    def _lookup(self, user_id: str) -> UserHistoryRecord | None:
        load_result = self._dataset_loader.load_user_history()
        uid = user_id.strip().lower()

        for record in load_result.records:
            if uid and record.user_id.strip().lower() == uid:
                return record

        return None

    # ------------------------------------------------------------------
    # Flag evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _evaluate_flags(record: UserHistoryRecord) -> list[HistoryRiskFlag]:
        """Parse history_flags (semicolon-delimited) into HistoryRiskFlag enums."""
        flags: list[HistoryRiskFlag] = []
        raw = record.history_flags.strip().lower()

        if not raw or raw == "none":
            return flags

        flag_parts = [part.strip() for part in raw.split(";") if part.strip()]

        for part in flag_parts:
            if part == "user_history_risk":
                flags.append(HistoryRiskFlag.USER_HISTORY_RISK)
            elif part == "manual_review_required":
                flags.append(HistoryRiskFlag.MANUAL_REVIEW_REQUIRED)

        return flags

    # ------------------------------------------------------------------
    # Risk scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_risk_score(flags: list[HistoryRiskFlag]) -> float:
        if not flags:
            return 0.0

        weights: dict[HistoryRiskFlag, float] = {
            HistoryRiskFlag.USER_HISTORY_RISK: 0.50,
            HistoryRiskFlag.MANUAL_REVIEW_REQUIRED: 0.25,
            HistoryRiskFlag.NO_HISTORY: 0.10,
        }

        total = sum(weights.get(f, 0.0) for f in flags)
        return round(min(total, 1.0), 2)

    # ------------------------------------------------------------------
    # Profile + summary
    # ------------------------------------------------------------------

    @staticmethod
    def _build_profile(record: UserHistoryRecord) -> UserProfile:
        return UserProfile(
            user_id=record.user_id,
            past_claim_count=record.past_claim_count,
            accept_claim=record.accept_claim,
            manual_review_claim=record.manual_review_claim,
            rejected_claim=record.rejected_claim,
            last_90_days_claim_count=record.last_90_days_claim_count,
            history_flags=record.history_flags,
            history_summary=record.history_summary,
        )

    @staticmethod
    def _build_summary(
        flags: list[HistoryRiskFlag],
        record: UserHistoryRecord,
    ) -> str:
        if not flags:
            return "No risk indicators found in user history."

        parts: list[str] = []
        if HistoryRiskFlag.USER_HISTORY_RISK in flags:
            parts.append(
                f"User history risk flagged ({record.past_claim_count} past claims, "
                f"{record.rejected_claim} rejected)"
            )
        if HistoryRiskFlag.MANUAL_REVIEW_REQUIRED in flags:
            parts.append("Manual review required by history flags")
        if HistoryRiskFlag.NO_HISTORY in flags:
            parts.append("No history record found")

        return "; ".join(parts) + "."
