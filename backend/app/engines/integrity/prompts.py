"""Prompt templates for the object validation sub-module.

The validation prompt instructs the VLM to check three things:
1. Does the image show the expected object?
2. Is the expected part visible?
3. Is any damage visible on the claimed part?
"""

# JSON Schema for structured output — matches the prompt's expected format
OBJECT_VALIDATION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "detected_object": {
            "type": "string",
            "description": "What object you see in the image.",
        },
        "object_matches_claim": {
            "type": "boolean",
            "description": "Whether the detected object matches the expected object.",
        },
        "claimed_part_visible": {
            "type": "boolean",
            "description": "Whether the claimed part is visible in the image.",
        },
        "damage_visible": {
            "type": "boolean",
            "description": "Whether damage is visible on the claimed part.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence in the analysis.",
        },
    },
    "required": [
        "detected_object",
        "object_matches_claim",
        "claimed_part_visible",
        "damage_visible",
        "confidence",
    ],
}

OBJECT_VALIDATION_PROMPT = """\
You are an image verification assistant.  The user claims this image
shows a specific object with a specific damaged part.

Expected object : {expected_object}
Expected part   : {expected_part}

Analyse the image and respond with a JSON object:
{{
  "detected_object": "<what object you see in the image>",
  "object_matches_claim": true/false,
  "claimed_part_visible": true/false,
  "damage_visible": true/false,
  "confidence": 0.0-1.0
}}

Rules:
- "object_matches_claim" is false if the image shows a completely
  different object (e.g. a laptop when a car was claimed).
- "claimed_part_visible" is false if the claimed part cannot be seen
  in the image (e.g. the windshield is not in frame).
- "damage_visible" is false if the claimed part looks intact with no
  visible cracks, dents, scratches, stains, or other damage.
- Do NOT guess — respond only with what you can confirm from the image.\
"""
