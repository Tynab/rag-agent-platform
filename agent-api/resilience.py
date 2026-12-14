"""
resilience.py — Retry/backoff, circuit breaker, hủy/hạn chót và StepResult cho agent-api
=======================================================================================

Mô tả
-----
Gom mọi cơ chế "chịu lỗi hạ tầng" của workflow vào một chỗ:

- ``call_with_retry(fn)``: thử lại lời gọi LLM khi lỗi HẠ TẦNG (mất kết nối, timeout,
  HTTP 5xx) với exponential backoff + jitter. Lỗi khác (prompt sai, lỗi logic) không
  thử lại. Thời gian chờ giữa hai lần thử dùng ``cancel_event.wait`` → hủy có hiệu lực ngay.
- ``CircuitBreaker``: đếm số lời gọi LIÊN TIẾP thất bại vì hạ tầng (sau khi đã hết lượt
  retry). Chạm ngưỡng → mở mạch → mọi lời gọi tiếp theo của run raise ``CircuitOpenError``
  → workflow dừng với status ``failed`` và lỗi rõ ràng, thay vì chạy tiếp 15 bước đều lỗi.
- ``RunContext``: cờ hủy (threading.Event), hạn chót (deadline, monotonic) và breaker của
  MỘT run (workflow hoặc bước đơn lẻ /agent/{role}). ``check()`` được gọi giữa các file /
  lời gọi LLM.
- ``StepScope`` / ``StepResult``: thu thập metric từng bước (duration_s, prompt_eval_count,
  eval_count, retries, model, số lời gọi LLM) và kết quả có kiểu (ok/output/error/metrics)
  thay cho quy ước tiền tố chuỗi "[LỖI trong X]".

Ngắt workflow — ``WorkflowInterrupted`` (BaseException)
-------------------------------------------------------
Hủy, hết hạn chót và mạch mở là tín hiệu DỪNG cả run, không phải lỗi của một bước. Lớp
gốc kế thừa BaseException (giống asyncio.CancelledError) để mọi ``except Exception`` của
từng bước / từng file KHÔNG nuốt nhầm tín hiệu — runner (app.py) bắt tường minh.

Ngữ cảnh hiện tại (contextvars)
-------------------------------
Node LangGraph và bước regen chạy đồng bộ trong thread worker → contextvar ``use_run`` /
``step_scope`` đặt ở đầu node có hiệu lực cho mọi lời gọi LLM bên trong. Không có run nào
được đặt (gọi hàm lẻ trong test, công cụ) → ``current_run()`` trả RunContext tạm thời
(không deadline, breaker riêng).

Biến môi trường
---------------
    LLM_MAX_RETRIES                 Số lần THỬ LẠI tối đa mỗi lời gọi LLM (mặc định 3).
    LLM_RETRY_BASE_SECONDS          Backoff gốc (giây, mặc định 2): chờ ~base·2^n (jitter ±50%).
    LLM_CIRCUIT_BREAKER_THRESHOLD   Số lời gọi liên tiếp lỗi hạ tầng để dừng workflow (mặc định 3;
                                    <= 0 = tắt breaker).
"""

from __future__ import annotations

import contextvars
import logging
import os
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

try:  # httpx là dependency của ollama / langchain-ollama
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
try:
    import requests.exceptions as _requests_exc
except ImportError:  # pragma: no cover
    _requests_exc = None  # type: ignore[assignment]

logger = logging.getLogger("agent-resilience")

T = TypeVar("T")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


# Đọc LÚC GỌI qua module (test monkeypatch được) — xem retry_settings().
LLM_MAX_RETRIES: int = _env_int("LLM_MAX_RETRIES", 3)
LLM_RETRY_BASE_SECONDS: float = _env_float("LLM_RETRY_BASE_SECONDS", 2.0)
LLM_CIRCUIT_BREAKER_THRESHOLD: int = _env_int("LLM_CIRCUIT_BREAKER_THRESHOLD", 3)
# Trần một lần chờ backoff (giây) — tránh 2·2^10 giây khi ai đó đặt retry lớn.
_RETRY_MAX_SLEEP_SECONDS = 60.0


# ── Tín hiệu dừng run ──────────────────────────────────────────────────────────

class WorkflowInterrupted(BaseException):  # noqa: N818 — tín hiệu điều khiển, không phải "Error"
    """Gốc của mọi tín hiệu dừng CẢ run (hủy, hết hạn chót, mạch mở). Xem docstring module."""


class WorkflowCancelled(WorkflowInterrupted):
    """Run bị hủy theo yêu cầu (POST /workflow/{id}/cancel hoặc client /agent ngắt kết nối)."""


class WorkflowDeadlineExceeded(WorkflowInterrupted):
    """Run vượt ngân sách thời gian WORKFLOW_MAX_SECONDS."""


class CircuitOpenError(WorkflowInterrupted):
    """Quá LLM_CIRCUIT_BREAKER_THRESHOLD lời gọi liên tiếp lỗi hạ tầng — dừng run."""


class StepFailedError(RuntimeError):
    """Một bước chạy xong nhưng thất bại (StepResult.ok=False) — dùng bởi run_single_step."""

    def __init__(self, result: StepResult) -> None:
        super().__init__(result.error or f"Bước '{result.role}' thất bại")
        self.result = result


# ── Phân loại lỗi hạ tầng ───────────────────────────────────────────────────────

def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def is_infra_error(exc: BaseException) -> bool:
    """True nếu *exc* (hoặc nguyên nhân của nó) là lỗi HẠ TẦNG đáng thử lại.

    Gồm: mất kết nối / timeout (httpx.TransportError, requests ConnectionError/Timeout,
    ConnectionError, TimeoutError) và phản hồi HTTP 5xx (httpx.HTTPStatusError,
    requests.HTTPError, ollama.ResponseError). Lỗi 4xx (model chưa pull, request sai) và
    lỗi logic KHÔNG phải lỗi hạ tầng.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (ConnectionError, TimeoutError)):
            return True
        if httpx is not None and isinstance(cur, httpx.TransportError) and not isinstance(
            cur, httpx.UnsupportedProtocol
        ):
            return True
        if _requests_exc is not None and isinstance(
            cur, (_requests_exc.ConnectionError, _requests_exc.Timeout, _requests_exc.ChunkedEncodingError)
        ):
            return True
        code = _status_code(cur)
        if code is not None and code >= 500:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# ── Circuit breaker ─────────────────────────────────────────────────────────────

class CircuitBreaker:
    """Đếm lời gọi LIÊN TIẾP thất bại vì hạ tầng; chạm *threshold* → mở mạch (vĩnh viễn cho run).

    threshold <= 0 → breaker tắt (không bao giờ mở). Một lời gọi thành công đặt lại bộ đếm.
    Thread-safe (một run có thể dùng breaker từ nhiều thread trong tương lai).
    """

    def __init__(self, threshold: int | None = None) -> None:
        self.threshold = LLM_CIRCUIT_BREAKER_THRESHOLD if threshold is None else threshold
        self._lock = threading.Lock()
        self.consecutive_failures = 0
        self.last_error: str | None = None
        self._open = False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0

    def record_failure(self, exc: BaseException) -> bool:
        """Ghi một lời gọi lỗi hạ tầng; trả True nếu lần này làm mạch MỞ."""
        with self._lock:
            self.consecutive_failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            if self.threshold > 0 and not self._open and self.consecutive_failures >= self.threshold:
                self._open = True
                return True
            return False

    def open_error(self) -> CircuitOpenError:
        return CircuitOpenError(
            f"Circuit breaker mở: {self.consecutive_failures} lời gọi LLM liên tiếp lỗi hạ tầng "
            f"(Ollama không phản hồi / timeout / HTTP 5xx) — dừng workflow. "
            f"Lỗi cuối: {self.last_error}"
        )


# ── Ngữ cảnh một run ────────────────────────────────────────────────────────────

class RunContext:
    """Cờ hủy + hạn chót + breaker của MỘT run. Xem docstring module."""

    def __init__(
        self,
        run_id: str = "",
        *,
        cancel_event: threading.Event | None = None,
        deadline: float | None = None,
        breaker: CircuitBreaker | None = None,
        max_seconds: float | None = None,
    ) -> None:
        self.run_id = run_id
        self.cancel_event = cancel_event or threading.Event()
        self.deadline = deadline
        self.max_seconds = max_seconds
        self.breaker = breaker or CircuitBreaker()

    @classmethod
    def with_budget(
        cls, run_id: str, max_seconds: float, cancel_event: threading.Event | None = None,
    ) -> RunContext:
        """RunContext có hạn chót = bây giờ + *max_seconds* (<= 0 → không hạn chót)."""
        deadline = time.monotonic() + max_seconds if max_seconds and max_seconds > 0 else None
        return cls(run_id, cancel_event=cancel_event, deadline=deadline, max_seconds=max_seconds or None)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def remaining(self) -> float | None:
        """Số giây còn lại tới hạn chót (None = không giới hạn; có thể âm)."""
        return None if self.deadline is None else self.deadline - time.monotonic()

    def deadline_exceeded(self) -> bool:
        rem = self.remaining()
        return rem is not None and rem <= 0

    def check(self) -> None:
        """Raise tín hiệu dừng nếu run đã bị hủy / hết hạn chót / mạch mở. Gọi giữa các bước nhỏ."""
        if self.cancel_event.is_set():
            raise WorkflowCancelled("Run đã bị hủy")
        if self.deadline_exceeded():
            raise WorkflowDeadlineExceeded(
                f"Vượt ngân sách thời gian {int(self.max_seconds or 0)}s"
            )
        if self.breaker.is_open:
            raise self.breaker.open_error()

    def sleep(self, seconds: float) -> None:
        """Chờ *seconds* giây nhưng thức dậy NGAY khi bị hủy; không ngủ quá hạn chót."""
        rem = self.remaining()
        if rem is not None:
            seconds = min(seconds, max(0.0, rem))
        if seconds > 0:
            self.cancel_event.wait(seconds)
        self.check()


_RUNS: dict[str, RunContext] = {}
_RUNS_LOCK = threading.Lock()
_CURRENT_RUN: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("agent_run", default=None)


def register_run(ctx: RunContext) -> None:
    """Đăng ký *ctx* theo run_id — node LangGraph tra lại qua state["run_id"]."""
    with _RUNS_LOCK:
        _RUNS[ctx.run_id] = ctx


def unregister_run(run_id: str) -> None:
    with _RUNS_LOCK:
        _RUNS.pop(run_id, None)


def get_run(run_id: str | None) -> RunContext | None:
    if not run_id:
        return None
    with _RUNS_LOCK:
        return _RUNS.get(run_id)


def current_run() -> RunContext:
    """RunContext đang hiệu lực; không có → RunContext tạm thời (không deadline, breaker riêng)."""
    ctx = _CURRENT_RUN.get()
    return ctx if ctx is not None else RunContext()


@contextmanager
def use_run(ctx: RunContext | None) -> Iterator[RunContext]:
    """Đặt *ctx* làm run hiện tại trong khối with (None → RunContext tạm thời)."""
    ctx = ctx or RunContext()
    token = _CURRENT_RUN.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_RUN.reset(token)


# ── Metric từng bước + StepResult ───────────────────────────────────────────────

@dataclass
class StepScope:
    """Bộ thu metric của MỘT bước (node / regen / /agent) — đặt bởi step_scope()."""

    role: str
    model: str
    started: float = field(default_factory=time.monotonic)
    llm_calls: int = 0
    llm_errors: int = 0
    retries: int = 0
    prompt_eval_count: int = 0
    eval_count: int = 0
    near_context_limit: bool = False
    failed: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def fail(self, error: str) -> None:
        """Đánh dấu bước THẤT BẠI (ví dụ coding role không sinh được file nào)."""
        self.failed = True
        self.error = error

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.llm_calls += 1
        self.prompt_eval_count += max(0, prompt_tokens)
        self.eval_count += max(0, completion_tokens)

    def metrics(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "duration_s": round(time.monotonic() - self.started, 3),
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "retries": self.retries,
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "near_context_limit": self.near_context_limit,
        }


_CURRENT_STEP: contextvars.ContextVar[StepScope | None] = contextvars.ContextVar("agent_step", default=None)


def current_step() -> StepScope | None:
    return _CURRENT_STEP.get()


@contextmanager
def step_scope(role: str, model: str) -> Iterator[StepScope]:
    scope = StepScope(role=role, model=model)
    token = _CURRENT_STEP.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_STEP.reset(token)


@dataclass
class StepResult:
    """Kết quả có kiểu của một bước: ok/output/error/metrics (+ extra: static_checks...).

    *output* là văn bản hiển thị/lưu vào step_outputs (giữ hợp đồng UI: bước lỗi vẫn bắt
    đầu "[LỖI trong {role}]"), nhưng luồng điều khiển chỉ dựa vào *ok*.
    """

    role: str
    ok: bool
    output: str
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def meta(self) -> dict[str, Any]:
        """Dict JSON-able gửi kèm node output (state["step_meta"][role])."""
        return {"ok": self.ok, "error": self.error, "metrics": dict(self.metrics), **self.extra}


def unavailable_marker(role: str) -> str:
    """Marker thay cho output của bước phụ thuộc đã thất bại (không đưa lỗi vào prompt)."""
    return f"[UNAVAILABLE: {role} failed]"


# ── Retry + backoff ─────────────────────────────────────────────────────────────

def backoff_delay(attempt: int, base: float | None = None) -> float:
    """Thời gian chờ trước lần thử lại thứ *attempt* (0-based): base·2^attempt, jitter ±50%."""
    base = LLM_RETRY_BASE_SECONDS if base is None else base
    if base <= 0:
        return 0.0
    raw = min(_RETRY_MAX_SLEEP_SECONDS, base * (2 ** attempt))
    return raw * (0.5 + random.random())  # noqa: S311 — jitter, không phải mật mã


def call_with_retry(
    fn: Callable[[], T],
    *,
    what: str,
    max_retries: int | None = None,
    on_retry: Callable[[BaseException], None] | None = None,
    on_error: Callable[[BaseException], None] | None = None,
) -> T:
    """Gọi *fn* với retry cho lỗi hạ tầng + breaker của run hiện tại.

    - Trước mỗi lần thử: ``run.check()`` (hủy / hạn chót / mạch mở → raise WorkflowInterrupted).
    - Lỗi hạ tầng (is_infra_error): chờ backoff_delay rồi thử lại, tối đa *max_retries* lần
      (mặc định LLM_MAX_RETRIES). Hết lượt → breaker.record_failure; mạch mở → raise
      CircuitOpenError (from exc), ngược lại raise lỗi gốc.
    - Lỗi khác: raise ngay (không thử lại, không tính vào breaker).
    - Thành công: breaker.record_success.
    """
    run = current_run()
    scope = current_step()
    retries = LLM_MAX_RETRIES if max_retries is None else max(0, max_retries)
    attempt = 0
    while True:
        run.check()
        try:
            result = fn()
        except WorkflowInterrupted:
            raise
        except Exception as exc:
            if on_error is not None:
                on_error(exc)
            if scope is not None:
                scope.llm_errors += 1
            if not is_infra_error(exc):
                raise
            if attempt >= retries:
                if run.breaker.record_failure(exc):
                    logger.error("%s: circuit breaker MỞ sau lỗi hạ tầng liên tiếp: %s", what, exc)
                    raise run.breaker.open_error() from exc
                raise
            delay = backoff_delay(attempt)
            attempt += 1
            if scope is not None:
                scope.retries += 1
            if on_retry is not None:
                on_retry(exc)
            logger.warning(
                "%s: lỗi hạ tầng (%s: %s) — thử lại %d/%d sau %.1fs",
                what, type(exc).__name__, exc, attempt, retries, delay,
            )
            run.sleep(delay)
            continue
        run.breaker.record_success()
        return result
