"""Placeholder prompt templates for the object validation sub-module."""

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
  "confidence": 0.0-1.0
}}

Do NOT guess — respond only with what you can confirm from the image.\
"""
