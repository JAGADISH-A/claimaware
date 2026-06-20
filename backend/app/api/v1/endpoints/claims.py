"""Claim API endpoints — process and evaluate claims."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from app.config.settings import Settings, get_settings
from app.core.dependencies import (
    get_claim_processing_orchestrator,
)
from app.orchestrator.interfaces.claim_processing_orchestrator import IClaimProcessingOrchestrator
from app.services.evaluation_service import EvaluationPipeline
from app.services.processing_service import ProcessingService

router = APIRouter()


@router.post("/process")
async def process_claims(
    settings: Annotated[Settings, Depends(get_settings)],
    orchestrator: Annotated[IClaimProcessingOrchestrator, Depends(get_claim_processing_orchestrator)],
) -> dict:
    """Process all claims from claims.csv and generate output.csv.

    Returns a summary with claims processed, runtime, and output.csv location.
    """
    try:
        service = ProcessingService(orchestrator=orchestrator, settings=settings)
        summary = await service.process_all()
        return summary
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing failed: {exc}",
        )


@router.post("/evaluate")
async def evaluate_claims(
    settings: Annotated[Settings, Depends(get_settings)],
    orchestrator: Annotated[IClaimProcessingOrchestrator, Depends(get_claim_processing_orchestrator)],
) -> dict:
    """Run evaluation against sample_claims.csv.

    First processes all claims, then evaluates predictions against
    ground-truth labels. Returns metrics summary and report location.
    """
    try:
        processing_service = ProcessingService(orchestrator=orchestrator, settings=settings)
        processing_summary = await processing_service.process_all()

        eval_pipeline = EvaluationPipeline(settings=settings)
        eval_metrics = await eval_pipeline.run()

        return {
            "processing": processing_summary,
            "evaluation": eval_metrics,
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation failed: {exc}",
        )
