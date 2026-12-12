"""Delete job folders older than the retention window."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time

from app.config import get_settings
from app.jobs import drop_job

log = logging.getLogger(__name__)


def purge_expired() -> int:
    settings = get_settings()
    root = settings.jobs_dir
    if not root.exists():
        return 0
    cutoff = time.time() - settings.retention_minutes * 60
    removed = 0
    for child in root.iterdir():
        try:
            if child.stat().st_mtime >= cutoff:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            drop_job(child.name)
            removed += 1
        except OSError:
            log.warning("Could not remove %s", child, exc_info=True)
    if removed:
        log.info("Removed %s expired job folder(s)", removed)
    return removed


async def cleanup_loop() -> None:
    while True:
        settings = get_settings()
        await asyncio.sleep(max(60, settings.retention_minutes * 30))
        try:
            purge_expired()
        except Exception:
            log.exception("Cleanup failed")
