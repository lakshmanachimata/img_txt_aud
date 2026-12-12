"""HTTP API and the local reading page."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Scope

from app.auth import APIKeyMiddleware
from app.cleanup import cleanup_loop, purge_expired
from app.config import ROOT, bind_problem, get_settings
from app.errors import UserInputError
from app.jobs import create_job, get_job, public_view
from app.llm import list_installed_models, load_model, mark_vision_skipped, resolve_model, vision_status
from app.pipeline import run_job
from app.tts import load_tts, mark_tts_skipped, tts_status
from app.validate import SUGGESTED_VOICES, validate_speed, validate_voice

log = logging.getLogger(__name__)
STATIC = ROOT / "static"
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".pdf"}
_JOB_ID = re.compile(r"[0-9a-f]{16}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    problem = bind_problem(settings)
    if problem:
        raise RuntimeError(problem)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "logs").mkdir(parents=True, exist_ok=True)
    if settings.skip_model_load:
        mark_vision_skipped()
        mark_tts_skipped()
        log.info("Model load skipped")
    else:
        tts_result, vision_result = await asyncio.gather(
            asyncio.to_thread(load_tts),
            asyncio.to_thread(_warm_vision),
        )
        log.info("Speech startup: %s", tts_result[1])
        log.info("Vision startup: %s", vision_result[1])
    purge_expired()
    cleaner = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        cleaner.cancel()
        with suppress(asyncio.CancelledError):
            await cleaner


def _warm_vision():
    from app.llm import warm_vision

    return warm_vision()


app = FastAPI(title="Local Reader", lifespan=lifespan)
app.add_middleware(APIKeyMiddleware)


class CachedStatic(StaticFiles):
    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@app.exception_handler(UserInputError)
async def user_input_error(_request, exc: UserInputError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health():
    settings = get_settings()
    vision_ok, vision_detail = await asyncio.to_thread(vision_status)
    speech_ok, speech_detail = tts_status()
    return {
        "status": "ok" if vision_ok and speech_ok else "degraded",
        "auth_required": settings.auth_required,
        "vision_model": settings.vision_model,
        "vision_ready": vision_ok,
        "vision_detail": vision_detail,
        "tts_model": settings.tts_model,
        "tts_ready": speech_ok,
        "tts_detail": speech_detail,
        "parallel_slots": settings.ollama_parallel,
        "max_pages": settings.max_pages,
        "max_upload_mb": settings.max_upload_mb,
        "retention_minutes": settings.retention_minutes,
    }


@app.get("/api/voices")
async def voices():
    return {"voices": SUGGESTED_VOICES}


@app.get("/api/models")
async def models():
    items = await asyncio.to_thread(list_installed_models)
    default = get_settings().vision_model
    if items and default not in {item["id"] for item in items}:
        default = items[0]["id"]
    return {"models": items, "default": default}


@app.post("/api/models/load")
async def load_selected_model(model: str = Form(...)):
    name = await asyncio.to_thread(resolve_model, model)
    ready, detail = await asyncio.to_thread(load_model, name)
    if not ready:
        raise HTTPException(status_code=503, detail=detail)
    return {"model": name, "ready": True, "detail": detail}


@app.post("/api/jobs", status_code=202)
async def create_processing_job(
    file: UploadFile = File(...),
    voice: str = Form("af_heart"),
    speed: float = Form(1.0),
    model: str = Form(""),
):
    job = await _launch(file, voice, speed, model)
    return public_view(job)


@app.get("/api/jobs/{job_id}")
async def read_job(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job.")
    return public_view(job)


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job.")
    job.cancel()
    return public_view(job)


@app.get("/api/jobs/{job_id}/audio/{kind}")
async def job_audio(job_id: str, kind: str):
    if kind not in {"full", "summary"} or not _JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Audio is not ready.")
    path = (get_settings().jobs_dir / job_id / f"{kind}.wav").resolve()
    root = (get_settings().jobs_dir / job_id).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(status_code=404, detail="Audio is not ready.")
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}_{kind}.wav")


@app.post("/process-image")
async def process_image(
    file: UploadFile = File(...),
    voice: str = Form("af_heart"),
    speed: float = Form(1.0),
    model: str = Form(""),
):
    """Wait for the full pipeline. Matches the single-shot curl workflow."""
    job = await _launch(file, voice, speed, model)
    await job.task
    if job.status == "completed" and job.result is not None:
        return job.result
    if job.status == "cancelled":
        raise HTTPException(status_code=499, detail="Cancelled.")
    raise HTTPException(status_code=job.error_code or 500, detail=job.error or "Processing failed.")


async def _launch(file: UploadFile, voice: str, speed: float, model: str):
    data, suffix = await _read_upload(file)
    voice_id, _lang = validate_voice(voice)
    speed_value = validate_speed(speed)
    model_name = await asyncio.to_thread(resolve_model, model)
    job = create_job()
    job.voice = voice_id
    job.speed = speed_value
    job.model = model_name
    job_dir = get_settings().jobs_dir / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / f"source{suffix}"
    source.write_bytes(data)
    job.task = asyncio.create_task(run_job(job, source, suffix))
    return job


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UserInputError("Unsupported file format. Use PNG, JPEG, WEBP, or PDF.")
    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if not data:
        raise UserInputError("The uploaded file is empty.")
    if len(data) > limit:
        raise UserInputError(f"File exceeds {get_settings().max_upload_mb} MB.")
    return data, suffix


app.mount("/static", CachedStatic(directory=STATIC), name="static")
