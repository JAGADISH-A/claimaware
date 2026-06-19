"""User history engine interface."""

from abc import ABC, abstractmethod

from app.engines.history.models import UserHistoryResult


class IUserHistoryEngine(ABC):
    """Contract for evaluating user history and generating risk flags."""

    @abstractmethod
    async def assess(self, user_id: str = "") -> UserHistoryResult:
        """Look up the user's history and produce a contextual risk assessment.

        Flags are informational only — they never override image evidence.
        """
        ...

    @abstractmethod
    async def get_profile(self, user_id: str = "") -> dict[str, object] | None:
        """Return the raw history record for the user, or ``None``."""
        ...
