"""API key checks. Audio players receive a job-scoped token because they cannot set headers."""

from __future__ import annotations

import hashlib
import hmac
import re
from urllib.parse import parse_qsl

from starlette.responses import JSONResponse

from app.config import get_settings

AUDIO_PATH = re.compile(r"^/api/jobs/([0-9a-f]{16})/audio/(full|summary)$")
PUBLIC_PATHS = {"/", "/api/health", "/api/voices", "/api/models", "/favicon.ico"}


def issue_audio_token(job_id: str, kind: str, api_key: str) -> str:
    if not api_key:
        return ""
    digest = hmac.new(api_key.encode(), f"{job_id}:{kind}".encode(), hashlib.sha256).hexdigest()
    return digest[:32]


def check_audio_token(job_id: str, kind: str, token: str, api_key: str) -> bool:
    if not api_key:
        return True
    expected = issue_audio_token(job_id, kind, api_key)
    return hmac.compare_digest(expected, token or "")


def audio_url(job_id: str, kind: str) -> str:
    base = f"/api/jobs/{job_id}/audio/{kind}"
    token = issue_audio_token(job_id, kind, get_settings().api_key)
    if not token:
        return base
    return f"{base}?token={token}"


class APIKeyMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = get_settings()
        if not settings.auth_required or _request_allowed(scope, settings.api_key):
            await self.app(scope, receive, send)
            return
        response = JSONResponse({"detail": "Missing or invalid API key."}, status_code=401)
        await response(scope, receive, send)


def _request_allowed(scope, api_key: str) -> bool:
    path = scope.get("path", "")
    if path in PUBLIC_PATHS or path.startswith("/static/"):
        return True
    headers = {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers", [])
    }
    presented = _presented_key(headers)
    if presented and _keys_match(presented, api_key):
        return True
    match = AUDIO_PATH.match(path)
    if match and scope.get("method") == "GET":
        job_id, kind = match.group(1), match.group(2)
        query = dict(parse_qsl(scope.get("query_string", b"").decode("latin-1")))
        return check_audio_token(job_id, kind, query.get("token", ""), api_key)
    return False


def _keys_match(presented: str, expected: str) -> bool:
    left = presented.encode()
    right = expected.encode()
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def _presented_key(headers: dict[str, str]) -> str:
    direct = headers.get("x-api-key", "").strip()
    if direct:
        return direct
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""
