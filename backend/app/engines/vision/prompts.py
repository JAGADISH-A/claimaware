"""Placeholder prompt templates for the vision analysis engine.

Templates are intentionally separated from the engine so prompt engineers
can iterate on them without touching orchestration code.  The final
prompting phase will refine these; the current versions are scaffolds.
"""

VISION_ANALYSIS_SYSTEM_PROMPT = """\
You are a damage-claim vision analyst.  Given one or more images of a
claimed item, produce a JSON object with:

1. detected_objects   – list of objects you can identify in each image.
                        Each item: {label, confidence, bounding_box?}
2. detected_damage    – list of visible damage instances.
                        Each item: {damage_type, description, confidence,
                                    bounding_box?}
3. damaged_parts      – list of specific object parts that are damaged.
                        Each item: {part_name, damage_type, severity,
                                    severity_score, confidence}
4. overall_severity   – one of: none, low, medium, high, critical
5. overall_severity_score – float 0.0 – 1.0
6. confidence         – your overall confidence in the analysis (0 – 1)

Valid damage types: crack, scratch, dent, water_damage, burn,
missing_part, discoloration, malfunction, other.

Valid part names: screen, back_cover, battery, camera, button,
charging_port, speaker, microphone, frame, lens, display, other.

Respond with JSON only.\
"""

VISION_ANALYSIS_USER_TEMPLATE = """\
Analyse the following image(s) for visible damage and identify the
affected object parts.

Return a JSON object matching the schema above.\
"""

SINGLE_IMAGE_TEMPLATE = """\
Analyse this image for damage.  Identify the object, any visible damage,
which parts are affected, and estimate severity.\
"""

MULTI_IMAGE_TEMPLATE = """\
Analyse these {image_count} images for damage.  Identify objects, visible
damage, affected parts, and estimate overall severity across all images.\
"""
