"""Ollama vision and summary calls. The model stays resident via keep_alive."""

from __future__ import annotations

import logging

from app.config import get_settings
from app.errors import PipelineError
from app.textutil import strip_markdown_debris

log = logging.getLogger(__name__)

EXTRACT_PROMPT = (
    "Extract all visible text from this image accurately. If there are charts or diagrams, "
    "describe their key data points clearly. Output plain prose only, without markdown, "
    "bullet markers, or special formatting symbols."
)

FIGURE_PROMPT = (
    "The body text of this page was already extracted and is quoted below. "
    "Describe charts, diagrams, photos, and any wording that appears only inside images. "
    "Skip content already present in the extracted text. If there is no additional visual "
    "information, return an empty response. Output plain prose only, without markdown.\n\n"
    "Extracted text:\n{text}"
)

_warm_ok = False
_warm_detail = "Not warmed up."
_skipped = False


def mark_vision_skipped() -> None:
    global _warm_ok, _warm_detail, _skipped
    _skipped = True
    _warm_ok = False
    _warm_detail = "Model load skipped."


def vision_status() -> tuple[bool, str]:
    if _skipped:
        return False, _warm_detail
    installed, detail = vision_ready()
    if not installed:
        return False, detail
    if not _warm_ok:
        return False, "Installed. It loads into memory on the next document."
    return True, "Resident in memory."


def vision_ready() -> tuple[bool, str]:
    settings = get_settings()
    try:
        listed = _client(timeout=5).list()
    except Exception as exc:
        return False, (
            f"Ollama is not reachable at {settings.ollama_host}. "
            f"Start it with: brew services start ollama. {exc}"
        )
    names = _model_names(listed)
    target = settings.vision_model
    if any(name == target or name.startswith(f"{target}:") for name in names):
        return True, "Installed."
    return False, f"Model {target} is not installed. Run: ollama pull {target}"


def warm_vision() -> tuple[bool, str]:
    global _warm_ok, _warm_detail, _skipped
    _skipped = False
    installed, detail = vision_ready()
    if not installed:
        _warm_ok = False
        _warm_detail = detail
        log.warning("Vision model unavailable: %s", detail)
        return False, detail
    try:
        chat("Reply with the single word ready.", images=None, temperature=0.0, num_predict=8)
    except PipelineError as exc:
        _warm_ok = False
        _warm_detail = str(exc)
        log.warning("Vision warmup failed: %s", exc)
        return False, str(exc)
    _warm_ok = True
    _warm_detail = "Resident in memory."
    log.info("Vision model %s is resident", get_settings().vision_model)
    return True, _warm_detail


def vision_extract(image_path: str) -> str:
    return chat(EXTRACT_PROMPT, images=[image_path], temperature=0.1, num_predict=None)


def vision_figures(image_path: str, extracted: str) -> str:
    prompt = FIGURE_PROMPT.format(text=extracted[:6000])
    return chat(prompt, images=[image_path], temperature=0.1, num_predict=500)


def summarize_text(text: str, sentences: str) -> str:
    prompt = (
        f"Summarize the following content in {sentences} clear, natural sentences suitable for "
        "voice narration. The source may contain page labels. Summarize the document as a whole. "
        "Do not use bullet points, headings, or markdown symbols.\n\n"
        f"{text}"
    )
    return chat(prompt, images=None, temperature=0.3, num_predict=500)


def chat(
    content: str,
    images: list[str] | None,
    temperature: float,
    num_predict: int | None,
) -> str:
    settings = get_settings()
    message: dict = {"role": "user", "content": content}
    if images:
        message["images"] = images
    options: dict = {"temperature": temperature, "num_ctx": settings.num_ctx}
    if num_predict is not None:
        options["num_predict"] = num_predict
    try:
        response = _client().chat(
            model=settings.vision_model,
            messages=[message],
            keep_alive=settings.keep_alive,
            options=options,
        )
    except Exception as exc:
        raise PipelineError(_ollama_message(exc)) from exc
    return strip_markdown_debris(_message_content(response))


def _client(timeout: float = 600):
    from ollama import Client

    settings = get_settings()
    try:
        return Client(host=settings.ollama_host, timeout=timeout)
    except TypeError:
        return Client(host=settings.ollama_host)


def _model_names(listed) -> list[str]:
    models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
    names: list[str] = []
    for model in models:
        if isinstance(model, dict):
            names.append(model.get("model") or model.get("name") or "")
        else:
            names.append(getattr(model, "model", None) or getattr(model, "name", "") or "")
    return [name for name in names if name]


def _message_content(response) -> str:
    if isinstance(response, dict):
        message = response.get("message", {})
        if isinstance(message, dict):
            return message.get("content") or ""
        return getattr(message, "content", "") or ""
    message = getattr(response, "message", None)
    if message is None:
        return ""
    if isinstance(message, dict):
        return message.get("content") or ""
    return getattr(message, "content", "") or ""


def _ollama_message(exc: Exception) -> str:
    settings = get_settings()
    status = getattr(exc, "status_code", None)
    text = str(exc)
    lowered = text.lower()
    if status == 404 or "not found" in lowered:
        return f"Ollama does not have {settings.vision_model}. Run: ollama pull {settings.vision_model}"
    if "connection" in lowered or "refused" in lowered or "connect" in lowered:
        return (
            f"Could not reach Ollama at {settings.ollama_host}. "
            "Start it with: brew services start ollama"
        )
    return f"Ollama request failed: {text}"
