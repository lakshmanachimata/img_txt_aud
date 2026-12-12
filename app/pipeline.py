"""Classify a document, read every page, summarize it, and synthesize speech."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np

from app.auth import audio_url
from app.config import get_settings
from app.errors import CancelledJob, PipelineError, UserInputError
from app.jobs import Job
from app.llm import model_installed, summarize_text, vision_extract, vision_figures
from app.pdf_doc import PageWork, document_kind, prepare_image, prepare_pdf
from app.textutil import (
    combine_pages,
    merge_body_and_figure,
    split_for_speech,
    split_for_summary,
    strip_repeated_margin_lines,
    truncate_for_speech,
)
from app.tts import synthesize_chunk, tts_status, write_waveform
from app.validate import validate_voice

log = logging.getLogger(__name__)

_ollama_sem: asyncio.Semaphore | None = None
_tts_sem: asyncio.Semaphore | None = None


def _ollama() -> asyncio.Semaphore:
    global _ollama_sem
    if _ollama_sem is None:
        _ollama_sem = asyncio.Semaphore(get_settings().ollama_parallel)
    return _ollama_sem


def _tts() -> asyncio.Semaphore:
    global _tts_sem
    if _tts_sem is None:
        _tts_sem = asyncio.Semaphore(get_settings().tts_parallel)
    return _tts_sem


async def run_job(job: Job, source: Path, suffix: str) -> None:
    try:
        job.status = "running"
        job.stage = "classify"
        job.message = "Classifying pages"
        model = job.model or get_settings().vision_model
        result = await process_document(
            source, suffix, source.parent, job.voice, job.speed, model, job
        )
        if job.cancelled():
            job.status = "cancelled"
            job.message = "Cancelled"
            return
        result["job_id"] = job.id
        result["full_audio_url"] = audio_url(job.id, "full") if result.pop("full_audio_ready") else None
        result["summary_audio_url"] = (
            audio_url(job.id, "summary") if result.pop("summary_audio_ready") else None
        )
        job.result = result
        job.status = "completed"
        job.stage = "done"
        job.message = "Finished"
    except CancelledJob:
        job.status = "cancelled"
        job.message = "Cancelled"
        job.error = None
    except UserInputError as exc:
        log.info("Job %s rejected: %s", job.id, exc)
        job.status = "failed"
        job.error = str(exc)
        job.error_code = 400
        job.message = str(exc)
    except PipelineError as exc:
        log.warning("Job %s failed: %s", job.id, exc)
        job.status = "failed"
        job.error = str(exc)
        lowered = str(exc).lower()
        unavailable = ("not installed" in lowered) or ("not reachable" in lowered) or ("could not reach" in lowered)
        job.error_code = 503 if unavailable else 500
        job.message = str(exc)
    except Exception as exc:
        log.exception("Job %s failed", job.id)
        job.status = "failed"
        job.error = str(exc) or "Processing failed."
        job.error_code = 500
        job.message = job.error


async def process_document(
    source: Path,
    suffix: str,
    job_dir: Path,
    voice: str,
    speed: float,
    model: str,
    progress: Job,
) -> dict:
    settings = get_settings()
    _ensure(progress)
    if suffix == ".pdf":
        pages = await asyncio.to_thread(
            prepare_pdf, source, job_dir, settings.pdf_dpi, settings.max_pages
        )
    else:
        pages = await asyncio.to_thread(prepare_image, source, job_dir)

    progress.update(
        stage="extract",
        pages_total=len(pages),
        pages_done=0,
        pages=[_page_public(page) for page in pages],
        message=f"Reading {len(pages)} page" + ("" if len(pages) == 1 else "s"),
    )
    if pages and all(page.extraction == "skipped" for page in pages):
        raise UserInputError("No readable pages were found in this file.")
    _ensure(progress)

    needs_model = any(page.extraction in {"vision", "native_text+vision"} for page in pages)
    model_ok, model_detail = (False, "")
    if needs_model or any(page.extraction != "skipped" for page in pages):
        model_ok, model_detail = await asyncio.to_thread(model_installed, model)

    async def read_page(page: PageWork) -> tuple[int, str, str | None]:
        text = ""
        error = None
        try:
            _ensure(progress)
            if page.extraction == "skipped":
                text = ""
            elif page.extraction == "vision":
                text, error = await _read_vision_page(page, model_ok, model_detail, model, progress)
            elif page.extraction == "native_text+vision":
                text, error = await _read_mixed_page(page, model_ok, model_detail, model, progress)
            else:
                text = page.text
        except CancelledJob:
            raise
        except Exception as exc:
            log.exception("Page %s failed", page.number)
            error = str(exc)
            text = page.text if page.extraction == "native_text+vision" else ""
        finally:
            progress.finish_page(page.number, text, error)
        return page.number, text, error

    results = await asyncio.gather(*(read_page(page) for page in pages))
    _ensure(progress)

    if not any(text.strip() for _number, text, _error in results):
        detail = model_detail if needs_model and not model_ok else "No readable content was found."
        errors = [error for _number, _text, error in results if error]
        raise PipelineError(errors[0] if errors else detail)

    by_number = {number: text for number, text, _error in results}
    ordered = [(page.number, by_number.get(page.number, "")) for page in pages]
    stripped = strip_repeated_margin_lines([text for _number, text in ordered])
    numbered = list(zip((number for number, _text in ordered), stripped, strict=True))
    extracted = combine_pages(numbered, label_pages=len(pages) > 1)
    warnings: list[str] = []
    for number, _text, error in results:
        if error:
            warnings.append(f"Page {number}: {error}")

    summary = ""
    if model_ok:
        progress.update(stage="summarize", message="Writing the summary")
        try:
            summary = await _summarize(extracted, model, progress)
        except CancelledJob:
            raise
        except PipelineError as exc:
            warnings.append(f"Summary skipped. {exc}")
    elif extracted.strip():
        warnings.append(f"Summary skipped. {model_detail}")

    speech_text, truncated = truncate_for_speech(extracted, settings.max_tts_chars)
    if truncated:
        warnings.append(
            f"Full speech uses the first {settings.max_tts_chars:,} characters of the extracted text."
        )

    full_ready = False
    summary_ready = False
    tts_ok, tts_detail = tts_status()
    if tts_ok and (speech_text.strip() or summary.strip()):
        progress.update(stage="speak", message="Creating speech")
        async with _tts():
            _ensure(progress)
            if speech_text.strip():
                await _speak(
                    speech_text,
                    job_dir / "full.wav",
                    voice,
                    speed,
                    progress,
                    "Speaking the full text",
                )
                full_ready = True
            _ensure(progress)
            if summary.strip():
                await _speak(
                    summary,
                    job_dir / "summary.wav",
                    voice,
                    speed,
                    progress,
                    "Speaking the summary",
                )
                summary_ready = True
    elif speech_text.strip() or summary.strip():
        warnings.append(f"Speech skipped. {tts_detail}")

    return {
        "document_kind": document_kind(pages),
        "model": model,
        "pages": progress.pages,
        "extracted_text": extracted,
        "summary_text": summary,
        "warnings": warnings,
        "full_audio_ready": full_ready,
        "summary_audio_ready": summary_ready,
    }


async def _read_vision_page(
    page: PageWork,
    model_ok: bool,
    model_detail: str,
    model: str,
    progress: Job,
) -> tuple[str, str | None]:
    if page.image_path is None:
        return "", "Rendered page image is missing."
    if not model_ok:
        return "", model_detail
    async with _ollama():
        _ensure(progress)
        text = await asyncio.to_thread(vision_extract, str(page.image_path.resolve()), model)
    return text, None


async def _read_mixed_page(
    page: PageWork,
    model_ok: bool,
    model_detail: str,
    model: str,
    progress: Job,
) -> tuple[str, str | None]:
    if not model_ok or page.image_path is None:
        reason = model_detail if not model_ok else "Rendered page image is missing."
        return page.text, f"Figure description skipped. {reason}"
    async with _ollama():
        _ensure(progress)
        figure = await asyncio.to_thread(
            vision_figures, str(page.image_path.resolve()), page.text, model
        )
    return merge_body_and_figure(page.text, figure), None


async def _summarize(text: str, model: str, progress: Job, depth: int = 0) -> str:
    chunks = split_for_summary(text, 7000)
    if not chunks:
        return ""

    async def one(chunk: str, sentences: str) -> str:
        _ensure(progress)
        async with _ollama():
            _ensure(progress)
            return await asyncio.to_thread(summarize_text, chunk, sentences, model)

    if len(chunks) == 1 or depth >= 4:
        return await one(chunks[0] if len(chunks) == 1 else text[:7000], "3 to 5")
    partials = await asyncio.gather(*(one(chunk, "2 or 3") for chunk in chunks))
    _ensure(progress)
    combined = "\n\n".join(part for part in partials if part.strip())
    if len(combined) > 7000:
        return await _summarize(combined, model, progress, depth + 1)
    return await one(combined, "3 to 5")


async def _speak(
    text: str,
    dest: Path,
    voice: str,
    speed: float,
    progress: Job,
    label: str,
) -> None:
    voice_id, lang = validate_voice(voice)
    chunks = split_for_speech(text)
    if not chunks:
        raise PipelineError("There is no text to speak.")
    pieces: list[np.ndarray] = []
    rate = 24000
    for index, chunk in enumerate(chunks, start=1):
        _ensure(progress)
        progress.update(message=f"{label}, part {index} of {len(chunks)}")
        audio, chunk_rate = await asyncio.to_thread(
            synthesize_chunk, chunk, voice_id, speed, lang
        )
        if audio.size == 0:
            continue
        if pieces:
            gap = int((chunk_rate or 24000) * 0.18)
            pieces.append(np.zeros(gap, dtype=np.float32))
        pieces.append(audio)
        rate = chunk_rate or rate
    await asyncio.to_thread(write_waveform, pieces, rate, dest)


def _page_public(page: PageWork) -> dict:
    return {
        "number": page.number,
        "kind": page.kind,
        "extraction": page.extraction,
        "reason": page.reason,
        "native_chars": page.native_chars,
        "ocr_chars": page.ocr_chars,
        "image_coverage": round(page.image_coverage, 3),
        "state": "pending",
        "preview": "" if page.extraction == "vision" else page.text[:180],
    }


def _ensure(progress: Job) -> None:
    if progress.cancelled():
        raise CancelledJob()
