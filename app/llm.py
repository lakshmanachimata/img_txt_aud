"""Ollama vision and summary calls. The model stays resident via keep_alive."""

from __future__ import annotations

import logging
import re
import time

from app.config import get_settings
from app.errors import PipelineError, UserInputError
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
_models_cache: tuple[float, list[dict]] | None = None
_MODEL_CACHE_SECONDS = 30
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,80}$")
_SKIP_FAMILIES = {"nomic-bert", "bert", "bert-embed"}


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
    return model_installed(get_settings().vision_model)


def model_installed(name: str) -> tuple[bool, str]:
    settings = get_settings()
    try:
        listed = _client(timeout=5).list()
    except Exception as exc:
        return False, (
            f"Ollama is not reachable at {settings.ollama_host}. "
            f"Start it with: brew services start ollama. {exc}"
        )
    names = [item[0] for item in _listed_models(listed)]
    if any(listed_name == name or listed_name.startswith(f"{name}:") for listed_name in names):
        return True, "Installed."
    return False, f"Model {name} is not installed. Run: ollama pull {name}"


def list_installed_models() -> list[dict]:
    """Language models from Ollama's list API, using the names Ollama reports."""
    global _models_cache
    now = time.monotonic()
    if _models_cache and now - _models_cache[0] < _MODEL_CACHE_SECONDS:
        return _models_cache[1]
    settings = get_settings()
    try:
        listed = _client(timeout=5).list()
    except Exception as exc:
        log.warning("Could not list Ollama models: %s", exc)
        models = [{"id": settings.vision_model, "label": settings.vision_model}]
        _models_cache = (now, models)
        return models
    models = models_from_list(listed)
    _models_cache = (now, models)
    return models


def models_from_list(listed) -> list[dict]:
    default = get_settings().vision_model
    models = [
        {"id": name, "label": name}
        for name, family in _listed_models(listed)
        if _is_language_model(name, family)
    ]
    models.sort(key=lambda item: (item["id"] != default, item["id"].lower()))
    return models


def resolve_model(model: str | None) -> str:
    """Accept a model from the Ollama list, or the configured default when omitted."""
    cleaned = (model or "").strip() or get_settings().vision_model
    if not _MODEL_NAME.fullmatch(cleaned):
        raise UserInputError("Unknown model.")
    choices = {item["id"] for item in list_installed_models()}
    if cleaned not in choices:
        raise UserInputError("Choose a model from the Ollama list.")
    return cleaned


def load_model(name: str) -> tuple[bool, str]:
    """Load a listed model into memory and keep it there."""
    try:
        chat(
            "Reply with the single word ready.",
            images=None,
            temperature=0.0,
            num_predict=8,
            model=name,
        )
    except PipelineError as exc:
        log.warning("Could not load %s: %s", name, exc)
        return False, str(exc)
    log.info("Model %s is resident", name)
    return True, "Resident in memory."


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


def vision_extract(image_path: str, model: str | None = None) -> str:
    return chat(EXTRACT_PROMPT, images=[image_path], temperature=0.1, num_predict=None, model=model)


def vision_figures(image_path: str, extracted: str, model: str | None = None) -> str:
    prompt = FIGURE_PROMPT.format(text=extracted[:6000])
    return chat(prompt, images=[image_path], temperature=0.1, num_predict=500, model=model)


def summarize_text(text: str, sentences: str, model: str | None = None) -> str:
    prompt = (
        f"Summarize the following content in {sentences} clear, natural sentences suitable for "
        "voice narration. The source may contain page labels. Summarize the document as a whole. "
        "Do not use bullet points, headings, or markdown symbols.\n\n"
        f"{text}"
    )
    return chat(prompt, images=None, temperature=0.3, num_predict=500, model=model)


def chat(
    content: str,
    images: list[str] | None,
    temperature: float,
    num_predict: int | None,
    model: str | None = None,
) -> str:
    settings = get_settings()
    chosen = (model or "").strip() or settings.vision_model
    message: dict = {"role": "user", "content": content}
    if images:
        message["images"] = images
    options: dict = {"temperature": temperature, "num_ctx": settings.num_ctx}
    if num_predict is not None:
        options["num_predict"] = num_predict
    try:
        response = _client().chat(
            model=chosen,
            messages=[message],
            think=False,
            keep_alive=settings.keep_alive,
            options=options,
        )
    except Exception as exc:
        raise PipelineError(_ollama_message(exc, chosen)) from exc
    return strip_markdown_debris(_message_content(response))


def _client(timeout: float = 600):
    from ollama import Client

    settings = get_settings()
    try:
        return Client(host=settings.ollama_host, timeout=timeout)
    except TypeError:
        return Client(host=settings.ollama_host)


def _listed_models(listed) -> list[tuple[str, str]]:
    models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
    rows: list[tuple[str, str]] = []
    for model in models:
        if isinstance(model, dict):
            name = model.get("model") or model.get("name") or ""
            details = model.get("details") or {}
            family = details.get("family") or "" if isinstance(details, dict) else ""
        else:
            name = getattr(model, "model", None) or getattr(model, "name", "") or ""
            details = getattr(model, "details", None)
            if isinstance(details, dict):
                family = details.get("family") or ""
            else:
                family = getattr(details, "family", "") or ""
        if name:
            rows.append((name, family or ""))
    return rows


def _is_language_model(name: str, family: str) -> bool:
    lowered_name = name.lower()
    lowered_family = family.lower()
    if "embed" in lowered_name or lowered_family in _SKIP_FAMILIES:
        return False
    return bool(lowered_family)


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


def _ollama_message(exc: Exception, model: str) -> str:
    settings = get_settings()
    status = getattr(exc, "status_code", None)
    text = str(exc)
    lowered = text.lower()
    if status == 404 or "not found" in lowered:
        return f"Ollama does not have {model}. Run: ollama pull {model}"
    if "connection" in lowered or "refused" in lowered or "connect" in lowered:
        return (
            f"Could not reach Ollama at {settings.ollama_host}. "
            "Start it with: brew services start ollama"
        )
    return f"Ollama request failed: {text}"
