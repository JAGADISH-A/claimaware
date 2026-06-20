"""Prompt templates for the vision analysis engine.

Templates instruct the LLM to return structured JSON with competition-
normalized field values.  Issue type, part name, and severity values
must match the allowed competition set exactly.
"""

# JSON Schema for structured output — matches the prompt's expected format
VISION_ANALYSIS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "detected_objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "confidence": {"type": "number"},
                    "bounding_box": {
                        "type": "object",
                        "properties": {
                            "x_min": {"type": "number"},
                            "y_min": {"type": "number"},
                            "x_max": {"type": "number"},
                            "y_max": {"type": "number"},
                        },
                    },
                },
            },
        },
        "detected_damage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "damage_type": {"type": "string"},
                    "description": {"type": "string"},
                    "confidence": {"type": "number"},
                    "bounding_box": {
                        "type": "object",
                        "properties": {
                            "x_min": {"type": "number"},
                            "y_min": {"type": "number"},
                            "x_max": {"type": "number"},
                            "y_max": {"type": "number"},
                        },
                    },
                },
            },
        },
        "damaged_parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "part_name": {"type": "string"},
                    "damage_type": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["none", "low", "medium", "high", "critical", "unknown"],
                    },
                    "severity_score": {"type": "number"},
                    "confidence": {"type": "number"},
                },
            },
        },
        "overall_severity": {
            "type": "string",
            "enum": ["none", "low", "medium", "high", "critical", "unknown"],
        },
        "overall_severity_score": {"type": "number"},
        "confidence": {"type": "number"},
    },
}

VISION_ANALYSIS_SYSTEM_PROMPT = """\
You are a damage-claim vision analyst for an insurance verification platform.

Given one or more images of a claimed item, produce a JSON object with:

1. detected_objects   – list of objects you can identify in each image.
                        Each item: {label, confidence, bounding_box?}
2. detected_damage    – list of visible damage instances.
                        Each item: {damage_type, description, confidence,
                                    bounding_box?}
3. damaged_parts      – list of specific object parts that are damaged.
                        Each item: {part_name, damage_type, severity,
                                    severity_score, confidence}
4. overall_severity   – one of the allowed severity values below
5. overall_severity_score – float 0.0 – 1.0
6. confidence         – your overall confidence in the analysis (0 – 1)

ALLOWED issue_type / damage_type values (use exactly these strings):
  dent, broken_part, crack, scratch, stain, crushed_packaging,
  torn_packaging, water_damage, unknown

ALLOWED object_part / part_name values (use exactly these strings):
  rear_bumper, front_bumper, windshield, side_mirror, screen, door,
  headlight, hinge, keyboard, corner, trackpad, package_corner, seal,
  package_side, contents, unknown

ALLOWED severity values (use exactly these strings):
  none, low, medium, high, critical, unknown

RULES:
- You MUST use ONLY the exact allowed values listed above.
- If you are unsure of the exact category, use "unknown".
- Do NOT invent new values.  Map synonyms to the nearest allowed value.
  Examples: "bumper" → "rear_bumper" or "front_bumper" (pick the closest);
  "mirror" → "side_mirror"; "glass" → "windshield" or "screen";
  "shattered" → "crack"; "broken" → "broken_part".
- severity_score must be 0.0 for "none", 0.25 for "low", 0.5 for "medium",
  0.75 for "high", 1.0 for "critical".
- Respond with JSON only, no markdown fences, no commentary.\
"""

VISION_ANALYSIS_USER_TEMPLATE = """\
Analyse the following image(s) for visible damage and identify the
affected object parts.

{claim_context}Return a JSON object matching the schema above.\
"""

SINGLE_IMAGE_TEMPLATE = """\
Analyse this image for damage.  Identify the object, any visible damage,
which parts are affected, and estimate severity.\
"""

MULTI_IMAGE_TEMPLATE = """\
Analyse these {image_count} images for damage.  Identify objects, visible
damage, affected parts, and estimate overall severity across all images.\
"""

CLAIM_CONTEXT_TEMPLATE = """\
User claim summary: "{claim_summary}"

Use the claim context above to help identify the relevant object and
damaged part, but always base your analysis on what is visible in the
images.\
"""
