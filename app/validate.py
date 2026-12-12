"""Request fields that are safe to pass into the models."""

from __future__ import annotations

import re

from app.errors import UserInputError

VOICE_LANG = {
    "af": "a",
    "am": "a",
    "bf": "b",
    "bm": "b",
    "ef": "e",
    "em": "e",
    "ff": "f",
    "fm": "f",
    "jf": "j",
    "jm": "j",
    "zf": "z",
    "zm": "z",
}

SUGGESTED_VOICES = [
    {"id": "af_heart", "label": "Heart · American female"},
    {"id": "af_bella", "label": "Bella · American female"},
    {"id": "af_nova", "label": "Nova · American female"},
    {"id": "af_sky", "label": "Sky · American female"},
    {"id": "am_adam", "label": "Adam · American male"},
    {"id": "am_echo", "label": "Echo · American male"},
    {"id": "bf_alice", "label": "Alice · British female"},
    {"id": "bf_emma", "label": "Emma · British female"},
    {"id": "bm_daniel", "label": "Daniel · British male"},
    {"id": "bm_george", "label": "George · British male"},
]

_VOICE = re.compile(r"[a-z]{2}_[a-z0-9]+")


def validate_voice(voice: str) -> tuple[str, str]:
    cleaned = (voice or "af_heart").strip().lower()
    if not _VOICE.fullmatch(cleaned):
        raise UserInputError("Unknown voice. Use a Kokoro voice such as af_heart.")
    prefix = cleaned.split("_", 1)[0]
    lang = VOICE_LANG.get(prefix)
    if lang is None:
        raise UserInputError("Unknown voice. Use a Kokoro voice such as af_heart.")
    return cleaned, lang


def validate_speed(speed: float | str) -> float:
    try:
        value = float(speed)
    except (TypeError, ValueError) as exc:
        raise UserInputError("Speed must be a number.") from exc
    if not 0.5 <= value <= 2.0:
        raise UserInputError("Speed must be between 0.5 and 2.0.")
    return value
