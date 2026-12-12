"""Kokoro speech synthesis through MLX. One model stays loaded for the process."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import get_settings
from app.errors import PipelineError
from app.textutil import split_for_speech

log = logging.getLogger(__name__)

_model = None
_error: str | None = "Not loaded."


def mark_tts_skipped() -> None:
    global _model, _error
    _model = None
    _error = "Model load skipped."


def tts_status() -> tuple[bool, str]:
    if _model is not None:
        return True, "Resident in memory."
    return False, _error or "Not loaded."


def load_tts() -> tuple[bool, str]:
    global _model, _error
    settings = get_settings()
    try:
        from mlx_audio.tts.utils import load_model

        log.info("Loading %s", settings.tts_model)
        model = load_model(settings.tts_model)
        _warm_voice(model)
        _model = model
        _error = None
        log.info("Speech model is resident")
        return True, "Resident in memory."
    except Exception as exc:
        _model = None
        _error = str(exc)
        log.warning("Speech model failed to load: %s", exc)
        return False, _error


def synthesize_chunk(text: str, voice: str, speed: float, lang_code: str) -> tuple[np.ndarray, int]:
    if _model is None:
        raise PipelineError(f"Speech model is not loaded. {_error or ''}".strip())
    pieces: list[np.ndarray] = []
    rate = 24000
    try:
        generated = _model.generate(text=text, voice=voice, speed=speed, lang_code=lang_code)
    except TypeError:
        generated = _model.generate(text=text, voice=voice, speed=speed)
    for result in generated:
        audio = as_float32(getattr(result, "audio", result))
        if audio.size == 0:
            continue
        pieces.append(audio)
        rate = int(getattr(result, "sample_rate", rate) or rate)
    if not pieces:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(pieces), rate


def write_waveform(pieces: list[np.ndarray], rate: int, dest: Path) -> None:
    if not pieces:
        raise PipelineError("The speech model returned no audio.")
    waveform = np.concatenate(pieces)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".part.wav")
    try:
        sf.write(str(temporary), waveform, rate)
        temporary.replace(dest)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def as_float32(audio) -> np.ndarray:
    array = np.asarray(np.array(audio, copy=True), dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim != 1:
        array = array.reshape(-1)
    return np.clip(array, -1.0, 1.0)


def chunk_count(text: str) -> int:
    return len(split_for_speech(text))


def _warm_voice(model) -> None:
    try:
        generated = model.generate(text="Ready.", voice="af_heart", speed=1.0, lang_code="a")
    except TypeError:
        generated = model.generate(text="Ready.", voice="af_heart", speed=1.0)
    for _result in generated:
        break
