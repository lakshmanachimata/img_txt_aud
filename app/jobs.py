"""In-memory jobs for one uvicorn process."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

_JOB_ID = re.compile(r"[0-9a-f]{16}")


@dataclass
class Job:
    id: str
    status: str = "queued"
    stage: str = "queued"
    message: str = "Waiting"
    pages_total: int = 0
    pages_done: int = 0
    pages: list = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    error_code: int = 500
    voice: str = "af_heart"
    speed: float = 1.0
    model: str = ""
    created_at: float = field(default_factory=time.time)
    task: object | None = None
    _cancelled: bool = False

    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True
        if self.status in {"queued", "running"}:
            self.status = "cancelled"
            self.message = "Cancelled"

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)

    def finish_page(self, number: int, text: str, error: str | None) -> None:
        self.pages_done += 1
        for page in self.pages:
            if page.get("number") != number:
                continue
            if error and text:
                page["state"] = "done"
                page["warning"] = error
            elif error:
                page["state"] = "failed"
                page["error"] = error
            else:
                page["state"] = "done"
            page["preview"] = (text or "")[:180]
            break
        self.message = f"Read {self.pages_done} of {self.pages_total} pages"


JOBS: dict[str, Job] = {}


def create_job() -> Job:
    job = Job(id=uuid.uuid4().hex[:16])
    JOBS[job.id] = job
    return job


def get_job(job_id: str) -> Job | None:
    if not _JOB_ID.fullmatch(job_id):
        return None
    return JOBS.get(job_id)


def drop_job(job_id: str) -> None:
    JOBS.pop(job_id, None)


def public_view(job: Job) -> dict:
    return {
        "job_id": job.id,
        "status": job.status,
        "stage": job.stage,
        "message": job.message,
        "pages_total": job.pages_total,
        "pages_done": job.pages_done,
        "pages": job.pages,
        "model": job.model,
        "error": job.error,
        "result": job.result,
    }
