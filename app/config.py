"""Runtime settings loaded from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Settings:
    api_key: str
    host: str
    port: int
    vision_model: str
    tts_model: str
    ollama_host: str
    ollama_parallel: int
    tts_parallel: int
    pdf_dpi: int
    max_pages: int
    max_upload_bytes: int
    retention_minutes: int
    max_tts_chars: int
    num_ctx: int
    keep_alive: int
    skip_model_load: bool
    data_dir: Path

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def auth_required(self) -> bool:
        return bool(self.api_key)

    @property
    def max_upload_mb(self) -> int:
        return max(1, self.max_upload_bytes // (1024 * 1024))


def bind_problem(settings: Settings) -> str | None:
    """Return a startup error when a non-local bind has no real API key."""
    if settings.host in LOCAL_HOSTS:
        return None
    key = settings.api_key
    if len(key) >= 16 and not key.startswith("REPLACE_"):
        return None
    return (
        "Set API_KEY to a random string of at least 16 characters before "
        f"binding HOST={settings.host}."
    )


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}.") from exc


@lru_cache
def get_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    data_dir = Path(os.environ.get("DATA_DIR", ROOT / "data")).expanduser()
    return Settings(
        api_key=os.environ.get("API_KEY", "").strip(),
        host=os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_int("PORT", 8000),
        vision_model=os.environ.get("VISION_MODEL", "qwen2.5vl:32b").strip(),
        tts_model=os.environ.get("TTS_MODEL", "mlx-community/Kokoro-82M-bf16").strip(),
        ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip(),
        ollama_parallel=max(1, _int("OLLAMA_PARALLEL", 4)),
        tts_parallel=max(1, _int("TTS_PARALLEL", 1)),
        pdf_dpi=max(72, _int("PDF_DPI", 200)),
        max_pages=max(1, _int("MAX_PAGES", 40)),
        max_upload_bytes=max(1, _int("MAX_UPLOAD_MB", 40)) * 1024 * 1024,
        retention_minutes=max(5, _int("RETENTION_MINUTES", 60)),
        max_tts_chars=max(1000, _int("MAX_TTS_CHARS", 80000)),
        num_ctx=max(2048, _int("OLLAMA_CONTEXT_LENGTH", 8192)),
        keep_alive=_int("OLLAMA_KEEP_ALIVE", -1),
        skip_model_load=os.environ.get("SKIP_MODEL_LOAD", "").strip() in {"1", "true", "yes"},
        data_dir=data_dir,
    )
