"""
agent_security.py — Xác thực Bearer, Host hợp lệ, giới hạn kích thước body (AUTH, M12)
=====================================================================================

Hợp đồng xác thực
-----------------
- Mọi route yêu cầu ``Authorization: Bearer <AGENT_API_TOKEN>`` (so sánh bằng
  ``hmac.compare_digest``), TRỪ: ``GET /health`` (Docker healthcheck) và UI tĩnh
  (``GET /ui``, ``GET /ui/``, ``GET /ui/static/*``). Sai/thiếu → 401 +
  ``WWW-Authenticate: Bearer``.
- AGENT_API_TOKEN rỗng → TẮT xác thực (log WARNING) — chỉ chấp nhận khi BIND_ADDR rỗng
  hoặc là loopback (127.0.0.1 / localhost / ::1). BIND_ADDR khác mà không có token →
  từ chối khởi động (check_startup_security raise RuntimeError).

Host hợp lệ (ALLOWED_HOSTS)
---------------------------
Danh sách phân tách bằng dấu phẩy (mặc định "localhost,127.0.0.1,agent-api"); "*" = mọi
host; "*.example.com" = mọi subdomain. Host sai → 400 (chống DNS rebinding tới UI/API).

Giới hạn body (MAX_REQUEST_BYTES)
---------------------------------
Content-Length vượt giới hạn → 413 ngay; body chunked vượt giới hạn khi đọc → 413.

Middleware đọc cấu hình qua callable MỖI request → app (và test) đổi được lúc chạy.
"""

from __future__ import annotations

import hmac
import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.exceptions import HTTPException

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

LOCAL_BIND_ADDRS = frozenset({"", "127.0.0.1", "localhost", "::1", "[::1]"})
DEFAULT_ALLOWED_HOSTS = "localhost,127.0.0.1,agent-api"

# Route không cần token: (method, path chính xác) và tiền tố path (GET/HEAD).
_EXEMPT_EXACT = frozenset({("GET", "/health"), ("GET", "/ui"), ("GET", "/ui/")})
_EXEMPT_PREFIXES = ("/ui/static/",)


def parse_allowed_hosts(raw: str | None) -> list[str]:
    value = DEFAULT_ALLOWED_HOSTS if raw is None or not raw.strip() else raw
    return [h.strip().lower() for h in value.split(",") if h.strip()]


def is_local_bind(addr: str | None) -> bool:
    return (addr or "").strip().lower() in LOCAL_BIND_ADDRS


def check_startup_security(token: str, bind_addr: str | None) -> bool:
    """True nếu xác thực bật. Không token + BIND_ADDR không phải loopback → RuntimeError."""
    if token:
        return True
    if not is_local_bind(bind_addr):
        raise RuntimeError(
            f"AGENT_API_TOKEN trống nhưng BIND_ADDR={bind_addr!r} không phải loopback — từ chối "
            "khởi động (API sẽ mở cho mọi máy trong mạng). Đặt AGENT_API_TOKEN hoặc BIND_ADDR=127.0.0.1. "
            f"/ AGENT_API_TOKEN is empty but BIND_ADDR={bind_addr!r} is not a loopback address — "
            "refusing to start an unauthenticated API. Set AGENT_API_TOKEN or bind to 127.0.0.1."
        )
    return False


def is_exempt(method: str, path: str) -> bool:
    method = "GET" if method == "HEAD" else method
    if (method, path) in _EXEMPT_EXACT:
        return True
    return method == "GET" and path.startswith(_EXEMPT_PREFIXES)


def token_matches(header_value: str | None, token: str) -> bool:
    """So khớp header Authorization với token (thời gian hằng)."""
    if not header_value:
        return False
    scheme, _, credentials = header_value.strip().partition(" ")
    if scheme.lower() != "bearer" or not credentials:
        return False
    return hmac.compare_digest(credentials.strip().encode("utf-8"), token.encode("utf-8"))


def host_allowed(host_header: str | None, allowed: list[str]) -> bool:
    if "*" in allowed:
        return True
    host = (host_header or "").strip().lower()
    if host.startswith("["):  # IPv6 [::1]:8091 → ::1 (ALLOWED_HOSTS ghi có hoặc không ngoặc)
        host = host[1: host.find("]")] if "]" in host else host[1:]
    else:
        host = host.split(":", 1)[0]
    for pattern in allowed:
        if pattern.startswith("*.") and (host.endswith(pattern[1:]) or host == pattern[2:]):
            return True
        if host == pattern.strip("[]"):
            return True
    return False


async def _send_json(send: Send, status: int, detail: str, headers: list[tuple[bytes, bytes]] | None = None) -> None:
    body = json.dumps({"detail": detail}, ensure_ascii=False).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *(headers or []),
        ],
    })
    await send({"type": "http.response.body", "body": body})


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class TrustedHostMiddleware:
    """Từ chối request có Host không nằm trong allowed_hosts() (400)."""

    def __init__(self, app: ASGIApp, allowed_hosts: Callable[[], list[str]]) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and not host_allowed(_header(scope, b"host"), self.allowed_hosts()):
            if scope["type"] == "http":
                await _send_json(send, 400, "Invalid host header")
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)


class BearerAuthMiddleware:
    """Bắt buộc Bearer token cho mọi route trừ is_exempt(); token() rỗng → không kiểm tra."""

    def __init__(self, app: ASGIApp, token: Callable[[], str]) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            token = self.token()
            if token and not is_exempt(scope.get("method", "GET"), scope.get("path", "")):
                if not token_matches(_header(scope, b"authorization"), token):
                    await _send_json(send, 401, "Unauthorized", [(b"www-authenticate", b"Bearer")])
                    return
        await self.app(scope, receive, send)


class _BodyTooLarge(HTTPException):
    """HTTPException 413: FastAPI chuyển lỗi đọc body thành 400 trừ HTTPException → giữ 413."""

    def __init__(self, limit: int) -> None:
        super().__init__(status_code=413, detail=f"Request body vượt giới hạn {limit} byte")


class BodySizeLimitMiddleware:
    """413 khi body vượt max_bytes() (Content-Length hoặc khi đọc body chunked). <= 0 → tắt."""

    def __init__(self, app: ASGIApp, max_bytes: Callable[[], int]) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limit = self.max_bytes()
        if scope["type"] != "http" or limit <= 0:
            await self.app(scope, receive, send)
            return
        declared = _header(scope, b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    await _send_json(send, 413, f"Request body vượt giới hạn {limit} byte")
                    return
            except ValueError:
                await _send_json(send, 400, "Invalid Content-Length")
                return
        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge(limit)
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not started:
                await _send_json(send, 413, f"Request body vượt giới hạn {limit} byte")
