"""Deterministic decision engine — consumes engine outputs only.

No LLM calls, no file I/O.  Reads structured outputs from the claim
understanding, vision analysis, image integrity, evidence requirement,
and user history engines, then applies deterministic rules to produce
a competition-compliant output record.
"""

from __future__ import annotations

from app.evaluation.models import DecisionInputs, DecisionOutputs
from app.evaluation.rule_engine import (
    aggregate_risk_flags,
    determine_verdict,
    evaluate_damage_match,
    evaluate_evidence_standard,
    evaluate_image_validity,
    evaluate_object_match,
    map_severity,
    select_supporting_images,
)
from app.logging import get_logger

logger = get_logger(__name__)


class DecisionEngine:
    """Produces a complete OutputRecord from structured engine outputs.

    The engine is stateless and deterministic — identical inputs always
    produce identical outputs.
    """

    async def evaluate(self, inputs: DecisionInputs) -> DecisionOutputs:
        """Run all decision rules and return a complete output record.

        Parameters
        ----------
        inputs:
            Pre-populated container holding every engine's result.

        Returns
        -------
        DecisionOutputs
            A fully populated output record ready for the competition
            submission format.
        """
        vision = inputs.vision_analysis
        integrity = inputs.image_integrity
        evidence = inputs.evidence_requirement
        history = inputs.user_history
        understanding = inputs.claim_understanding

        is_valid, quality_flags = evaluate_image_validity(integrity)

        evidence_met, evidence_reason = evaluate_evidence_standard(
            evidence, len(inputs.image_paths), is_valid,
        )

        object_matches, object_desc = evaluate_object_match(understanding, vision)
        damage_matches, damage_desc = evaluate_damage_match(understanding, vision)

        damage_absent = (
            not vision.damaged_parts
            and not vision.detected_damage
            and not damage_matches
        )

        verdict, justification = determine_verdict(
            object_matches=object_matches,
            damage_matches=damage_matches,
            damage_absent=damage_absent,
            has_valid_images=is_valid,
            evidence_standard_met=evidence_met,
            has_detected_objects=bool(vision.detected_objects or vision.damaged_parts),
        )

        if not damage_matches and not damage_absent and object_matches:
            justification = damage_desc

        risk_flags = aggregate_risk_flags(integrity, history, quality_flags)

        supporting_images = select_supporting_images(vision, integrity, inputs.image_paths)

        severity = map_severity(vision)

        issue_type = understanding.damage_type.value
        object_part = understanding.claimed_part.value

        output = DecisionOutputs(
            evidence_standard_met=evidence_met,
            evidence_standard_met_reason=evidence_reason,
            risk_flags=";".join(risk_flags) if risk_flags else "none",
            issue_type=issue_type,
            object_part=object_part,
            claim_status=verdict,
            claim_status_justification=justification,
            supporting_image_ids=";".join(supporting_images),
            valid_image="true" if is_valid else "false",
            severity=severity,
        )

        logger.info(
            "Decision: user=%s status=%s evidence=%s severity=%s risk_flags=%s",
            inputs.user_id,
            output.claim_status,
            output.evidence_standard_met,
            output.severity,
            output.risk_flags,
        )

        return output
