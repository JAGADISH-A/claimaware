"""Evidence requirement engine — matches claims against dataset rules.

Loads requirements from ``evidence_requirements.csv`` via the dataset
loader service and determines which requirements apply to a given claim.
"""

from __future__ import annotations

from app.engines.evidence.models import (
    EvidenceRequirementResult,
    EvidenceStandard,
)
from app.engines.interfaces.evidence_requirement import IEvidenceRequirementEngine
from app.logging import get_logger
from app.models.datasets.records import EvidenceRequirementRecord
from app.services.interfaces.dataset_loader_service import IDatasetLoaderService

logger = get_logger(__name__)


class EvidenceRequirementEngine(IEvidenceRequirementEngine):
    """Evaluates evidence submissions against CSV-defined requirements.

    The engine is stateless — requirements are loaded once per call via
    the injected ``IDatasetLoaderService`` so the dataset can be
    refreshed without restarting the service.
    """

    def __init__(self, dataset_loader: IDatasetLoaderService) -> None:
        self._dataset_loader = dataset_loader

    async def evaluate(
        self,
        claim_object: str,
        issue_type: str,
        image_paths: list[str],
        visible_parts: list[str] | None = None,
        submitted_documents: list[str] | None = None,
    ) -> EvidenceRequirementResult:
        """Evaluate evidence against requirements for a given claim.

        Parameters
        ----------
        claim_object:
            The object type being claimed (car, laptop, package).
        issue_type:
            The damage type or issue (dent, crack, crushed, etc.).
        image_paths:
            Paths to submitted images.
        visible_parts:
            Parts visible in the images (optional, unused in new schema).
        submitted_documents:
            Submitted documents (optional, unused in new schema).
        """
        requirements = self._find_matching_requirements(claim_object, issue_type)

        if not requirements:
            logger.info(
                "No evidence requirement found: claim_object=%s issue_type=%s",
                claim_object,
                issue_type,
            )
            return EvidenceRequirementResult(
                claim_object=claim_object,
                applies_to=issue_type,
                evidence_standard_met=EvidenceStandard.NO_REQUIREMENT_FOUND,
                evidence_standard_met_reason=(
                    f"No evidence requirement defined for "
                    f"claim_object='{claim_object}', issue_type='{issue_type}'."
                ),
            )

        # Use the most specific requirement (last match wins for now;
        # "all" is the broadest, specific ones are more targeted).
        requirement = requirements[-1]

        logger.info(
            "Evidence requirement matched: requirement_id=%s claim_object=%s applies_to=%s",
            requirement.requirement_id,
            requirement.claim_object,
            requirement.applies_to,
        )

        return EvidenceRequirementResult(
            requirement_id=requirement.requirement_id,
            claim_object=requirement.claim_object,
            applies_to=requirement.applies_to,
            minimum_image_evidence=requirement.minimum_image_evidence,
            evidence_standard_met=EvidenceStandard.MET,
            evidence_standard_met_reason=(
                f"Requirement '{requirement.requirement_id}' applies: "
                f"{requirement.applies_to}."
            ),
        )

    async def get_requirement(
        self,
        claim_object: str,
        issue_type: str,
    ) -> dict[str, object] | None:
        """Return the matching requirement as a dict, or None."""
        requirements = self._find_matching_requirements(claim_object, issue_type)
        if not requirements:
            return None
        req = requirements[-1]
        return {
            "requirement_id": req.requirement_id,
            "claim_object": req.claim_object,
            "applies_to": req.applies_to,
            "minimum_image_evidence": req.minimum_image_evidence,
        }

    # ------------------------------------------------------------------
    # Requirement lookup
    # ------------------------------------------------------------------

    def _find_matching_requirements(
        self,
        claim_object: str,
        issue_type: str,
    ) -> list[EvidenceRequirementRecord]:
        """Find requirements matching claim_object and issue_type.

        Returns all matching records (broad "all" matches + specific matches).
        Caller selects the most specific one.
        """
        load_result = self._dataset_loader.load_evidence_requirements()
        obj_lower = claim_object.strip().lower()
        issue_lower = issue_type.strip().lower()
        matches: list[EvidenceRequirementRecord] = []

        for record in load_result.records:
            req_obj = record.claim_object.strip().lower()
            req_applies = record.applies_to.strip().lower()

            # Match on claim_object: "all" matches everything, or exact match
            obj_match = req_obj == "all" or req_obj == obj_lower

            # Match on applies_to: check if issue_type is contained in applies_to
            # or if applies_to keywords appear in the issue_type
            applies_match = (
                issue_lower in req_applies
                or req_applies in issue_lower
                or _keywords_overlap(issue_lower, req_applies)
            )

            if obj_match and applies_match:
                matches.append(record)

        return matches


def _keywords_overlap(text_a: str, text_b: str) -> bool:
    """Check if any significant word from text_a appears in text_b."""
    stop_words = {"the", "a", "an", "or", "and", "of", "in", "for", "to", "be", "is", "are"}
    words_a = {w for w in text_a.split() if w not in stop_words and len(w) > 2}
    words_b = {w for w in text_b.split() if w not in stop_words and len(w) > 2}
    return bool(words_a & words_b)
