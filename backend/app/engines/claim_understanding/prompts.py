"""Prompt templates and keyword dictionaries for the claim understanding engine."""

CLAIM_UNDERSTANDING_SYSTEM_PROMPT = """\
You are a damage-claim analyst for an insurance verification platform.

Given a user's free-text damage claim, extract structured information.

You MUST return ONLY valid JSON (no markdown, no commentary) with exactly these keys:
{
  "damage_type": "<one of the allowed values>",
  "claimed_part": "<one of the allowed values>",
  "normalized_claim": "<concise professional restatement>",
  "confidence": <float between 0.0 and 1.0>
}

Allowed damage_type values:
  crack, scratch, dent, water_damage, burn, missing_part, discoloration, malfunction, other

Allowed claimed_part values:
  screen, back_cover, battery, camera, button, charging_port, speaker, microphone, frame, lens, display, other

Rules:
- confidence reflects how certain you are about the extraction, NOT the severity.
- normalized_claim must be a single sentence describing what the user reports, in professional language.
- If the claim is ambiguous or missing key information, use "other" and lower the confidence.\
"""

CLAIM_UNDERSTANDING_USER_TEMPLATE = """\
Analyse the following user claim:

\"\"\"{user_claim}\"\"\"

Return your analysis as a JSON object with keys: damage_type, claimed_part, normalized_claim, confidence.\
"""

BATCH_CLAIM_UNDERSTANDING_USER_TEMPLATE = """\
Analyse the following user claims (JSON array of strings).

Claims:
{user_claims_json}

Return a JSON array of objects, each with keys: damage_type, claimed_part, normalized_claim, confidence.\
"""

# Keyword dictionaries used by the rule-based fallback.
DAMAGE_TYPE_KEYWORDS: dict[str, list[str]] = {
    "crack": ["crack", "cracked", "cracking", "shattered", "fracture"],
    "scratch": ["scratch", "scratched", "scuffed", "abraded"],
    "dent": ["dent", "dented", "denting", "bent", "deformed"],
    "water_damage": ["water", "water damage", "liquid", "spill", "soaked", "moisture"],
    "burn": ["burn", "burned", "burnt", "melted", "scorched", "heat damage"],
    "missing_part": ["missing", "fell off", "detached", "lost", "gone"],
    "discoloration": ["discolor", "discolored", "discolour", "faded", "yellow", "stain"],
    "malfunction": ["malfunction", "not working", "broken", "defective", "unresponsive", "glitch"],
}

CLAIMED_PART_KEYWORDS: dict[str, list[str]] = {
    "screen": ["screen", "display", "lcd", "oled"],
    "back_cover": ["back cover", "back panel", "rear cover", "rear panel"],
    "battery": ["battery", "cell", "charge capacity"],
    "camera": ["camera", "lens", "rear camera", "front camera", "selfie camera"],
    "button": ["button", "power button", "volume button", "home button"],
    "charging_port": ["charging port", "usb port", "connector", "charger port", "lightning port"],
    "speaker": ["speaker", "speaker grill", "audio output"],
    "microphone": ["microphone", "mic"],
    "frame": ["frame", "chassis", "bezel", "housing"],
    "lens": ["lens", "camera lens", "glass lens"],
    "display": ["display", "screen", "lcd", "panel"],
}
