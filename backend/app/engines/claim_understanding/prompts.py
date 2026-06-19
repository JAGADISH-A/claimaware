"""Placeholder prompt templates for the claim understanding engine.

These templates will be refined during the final prompting phase.
The current structure is a scaffold for the prompt engineering workflow.
"""

CLAIM_UNDERSTANDING_SYSTEM_PROMPT = """\
You are a damage-claim analyst.  Given a user's free-text claim, extract:
1. damage_type   – one of: crack, scratch, dent, water_damage, burn,
                   missing_part, discoloration, malfunction, other
2. claimed_part  – one of: screen, back_cover, battery, camera, button,
                   charging_port, speaker, microphone, frame, lens,
                   display, other
3. normalized_claim – a concise, professional restatement of the claim
4. confidence    – a float between 0 and 1

Respond with JSON only.\
"""

CLAIM_UNDERSTANDING_USER_TEMPLATE = """\
Analyse the following user claim:

\"\"\"{user_claim}\"\"\"

Return your analysis as JSON with keys:
damage_type, claimed_part, normalized_claim, confidence.\
"""

BATCH_CLAIM_UNDERSTANDING_USER_TEMPLATE = """\
Analyse the following user claims (JSON array of strings).

Claims:
{user_claims_json}

Return a JSON array of objects, each with keys:
damage_type, claimed_part, normalized_claim, confidence.\
"""

# Placeholder dictionary for rule-based fallback (non-LLM path).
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
