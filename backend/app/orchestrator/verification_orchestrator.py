"""Verification orchestrator — backward-compatible alias."""

from app.orchestrator.claim_processing_orchestrator import (
    ClaimProcessingOrchestrator as VerificationOrchestrator,
)

__all__ = ["VerificationOrchestrator"]
