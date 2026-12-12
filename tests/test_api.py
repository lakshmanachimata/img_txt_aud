import time
import wave
from pathlib import Path

from app.auth import check_audio_token, issue_audio_token
from app.config import Settings, bind_problem, get_settings


def test_audio_token_matches_only_its_job():
    token = issue_audio_token("abc123abc123abcd", "full", "test-key-value-123")
    assert check_audio_token("abc123abc123abcd", "full", token, "test-key-value-123")
    assert not check_audio_token("abc123abc123abcd", "summary", token, "test-key-value-123")
    assert check_audio_token("abc123abc123abcd", "full", "", "")


def test_remote_bind_requires_a_long_key(tmp_path: Path):
    remote = _settings(tmp_path, host="0.0.0.0", api_key="short")
    local = _settings(tmp_path, host="127.0.0.1", api_key="")
    assert bind_problem(remote)
    assert bind_problem(local) is None
    assert bind_problem(_settings(tmp_path, host="0.0.0.0", api_key="a" * 24)) is None


def test_health_and_voices_are_public():
    with _client() as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["auth_required"] is True
        assert body["vision_ready"] is False
        voices = client.get("/api/voices")
        assert voices.status_code == 200
        assert any(item["id"] == "af_heart" for item in voices.json()["voices"])


def test_missing_or_wrong_key_is_rejected():
    with _client() as client:
        missing = client.post("/process-image", files={"file": ("a.png", b"nope", "image/png")})
        assert missing.status_code == 401
        wrong = client.post(
            "/api/jobs",
            headers={"X-API-Key": "nope"},
            files={"file": ("a.png", b"nope", "image/png")},
        )
        assert wrong.status_code == 401


def test_unsupported_file_is_a_client_error():
    with _client() as client:
        response = client.post(
            "/process-image",
            headers={"Authorization": "Bearer test-key-value-123"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]


def test_audio_download_accepts_a_job_token():
    job_id = "abc123abc123abcd"
    folder = get_settings().jobs_dir / job_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.wav"
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 80)
    token = issue_audio_token(job_id, "summary", get_settings().api_key)
    with _client() as client:
        denied = client.get(f"/api/jobs/{job_id}/audio/summary")
        assert denied.status_code == 401
        allowed = client.get(f"/api/jobs/{job_id}/audio/summary", params={"token": token})
        assert allowed.status_code == 200
        assert allowed.headers["content-type"].startswith("audio/wav")
        via_header = client.get(
            f"/api/jobs/{job_id}/audio/full",
            headers={"X-API-Key": get_settings().api_key},
        )
        assert via_header.status_code == 404


def test_expired_job_folders_are_removed(tmp_path: Path):
    from app.cleanup import purge_expired

    root = get_settings().jobs_dir
    root.mkdir(parents=True, exist_ok=True)
    old = root / "old-job"
    fresh = root / "fresh-job"
    old.mkdir(exist_ok=True)
    fresh.mkdir(exist_ok=True)
    (old / "full.wav").write_bytes(b"old")
    (fresh / "full.wav").write_bytes(b"new")
    old_time = time.time() - 7200
    os_utime(old, old_time)
    assert purge_expired() >= 1
    assert not old.exists()
    assert fresh.exists()


def test_model_choices_come_from_the_ollama_list_names():
    from app.llm import models_from_list

    listed = {
        "models": [
            {"name": "qwen2.5vl:32b", "details": {"family": "qwen25vl"}},
            {"name": "mistral:latest", "details": {"family": "llama"}},
            {"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}},
            {"name": "x/flux2-klein:4b", "details": {"family": ""}},
            {"name": "qwen2.5:7b", "details": {"family": "qwen2"}},
        ]
    }
    assert [item["id"] for item in models_from_list(listed)] == [
        "qwen2.5vl:32b",
        "mistral:latest",
        "qwen2.5:7b",
    ]
    assert models_from_list(listed)[0]["label"] == "qwen2.5vl:32b"


def test_model_choices_are_public_and_rejected_when_unknown(monkeypatch):
    choices = [
        {"id": "qwen2.5vl:7b", "label": "qwen2.5vl:7b"},
        {"id": "qwen2.5:7b", "label": "qwen2.5:7b"},
    ]
    monkeypatch.setattr("app.llm.list_installed_models", lambda: choices)
    monkeypatch.setattr("app.main.list_installed_models", lambda: choices)
    with _client() as client:
        listed = client.get("/api/models")
        assert listed.status_code == 200
        body = listed.json()
        assert [item["id"] for item in body["models"]] == ["qwen2.5vl:7b", "qwen2.5:7b"]
        rejected = client.post(
            "/api/jobs",
            headers={"X-API-Key": "test-key-value-123"},
            data={"model": "missing:latest", "voice": "af_heart", "speed": "1"},
            files={"file": ("note.png", b"\x89PNG\r\n", "image/png")},
        )
        assert rejected.status_code == 400
        assert "Ollama list" in rejected.json()["detail"]


def test_selecting_a_listed_model_loads_it(monkeypatch):
    loaded: list[str] = []
    choices = [{"id": "qwen2.5:7b", "label": "qwen2.5:7b"}]
    monkeypatch.setattr("app.llm.list_installed_models", lambda: choices)
    monkeypatch.setattr("app.main.load_model", lambda name: loaded.append(name) or (True, "Resident in memory."))
    with _client() as client:
        response = client.post(
            "/api/models/load",
            headers={"X-API-Key": "test-key-value-123"},
            data={"model": "qwen2.5:7b"},
        )
        assert response.status_code == 200
        assert response.json()["model"] == "qwen2.5:7b"
        assert response.json()["ready"] is True
        assert loaded == ["qwen2.5:7b"]


def test_text_pdf_is_extracted_without_the_vision_model(tmp_path: Path, monkeypatch):
    import asyncio

    import pymupdf

    from app.jobs import create_job
    from app.pipeline import run_job

    monkeypatch.setattr(
        "app.pipeline.model_installed",
        lambda _name: (False, "Model load skipped."),
    )

    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        "The harbor report says tides were moderate and freight moved on schedule. " * 12,
        fontsize=11,
    )
    job = create_job()
    job_dir = get_settings().jobs_dir / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / "source.pdf"
    document.save(source)
    document.close()

    asyncio.run(run_job(job, source, ".pdf"))

    assert job.status == "completed"
    assert job.result is not None
    assert job.result["document_kind"] == "text"
    assert "harbor report" in job.result["extracted_text"]
    assert job.result["pages"][0]["extraction"] == "native_text"
    assert job.result["full_audio_url"] is None
    assert any("Summary skipped" in warning or "Speech skipped" in warning for warning in job.result["warnings"])


def _client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        api_key="",
        host="127.0.0.1",
        port=8000,
        vision_model="qwen2.5vl:32b",
        tts_model="mlx-community/Kokoro-82M-bf16",
        ollama_host="http://127.0.0.1:11434",
        ollama_parallel=4,
        tts_parallel=1,
        pdf_dpi=200,
        max_pages=40,
        max_upload_bytes=40 * 1024 * 1024,
        retention_minutes=60,
        max_tts_chars=80000,
        num_ctx=8192,
        keep_alive=-1,
        skip_model_load=True,
        data_dir=tmp_path,
    )
    values.update(overrides)
    return Settings(**values)


def os_utime(path: Path, when: float) -> None:
    import os

    os.utime(path, (when, when))
