"""
app.py — API điều phối SDLC Agent của rag-agent-platform (cổng 8091)
====================================================================

Mô tả
-----
FastAPI application điều phối toàn bộ quy trình SDLC 15 bước thông qua LangGraph.
Mỗi bước là một AI agent độc lập với model, system prompt và dependency riêng biệt.
Workflow chạy bất đồng bộ trong thread worker của hàng đợi FIFO (WORKFLOW_CONCURRENCY slot)
và cập nhật trạng thái real-time.

Bảo mật (agent_security.py)
---------------------------
Mọi route (trừ GET /health, GET /ui, /ui/ và /ui/static/*) yêu cầu header
``Authorization: Bearer <AGENT_API_TOKEN>`` (401 + WWW-Authenticate: Bearer). Token rỗng →
tắt xác thực (WARNING) và chỉ được phép khi BIND_ADDR rỗng/loopback. Host ngoài
ALLOWED_HOSTS → 400; body > MAX_REQUEST_BYTES → 413; hàng đợi đầy → 429.

Danh sách endpoint
------------------
GET  /health
    Liveness rẻ (không I/O): trạng thái service, URL Ollama, URL RAG và số lượng agent.
    Dùng bởi Docker healthcheck và giám sát bên ngoài. Không cần token.

GET  /health/ready
    Readiness: Ollama /api/tags + SQLite (timeout ngắn); 503 khi chưa sẵn sàng.

GET  /metrics
    Prometheus text format (agent_metrics.py).

GET  /workflow/{workflow_id}/status
    Trạng thái NHẸ cho UI poll (không step_outputs) + ETag / If-None-Match → 304.

GET  /agents
    Liệt kê cấu hình đầy đủ của 15 agent: step_id, name, model, depends_on.

GET  /ui
    Phục vụ giao diện web SDLC Workflow (file static/workflow.html).

GET  /ui/static/{path}
    File tĩnh của UI (thư mục static/, gồm cả thư viện JS vendor trong static/vendor/).

POST /agent/{role}
    Chạy đồng bộ một agent đơn lẻ theo role chỉ định.
    Nhận AgentStepRequest (user_input, project, prev_outputs, tech_stack, rag_enabled, rag_top_k).
    Trả về AgentStepResponse (role, name, model, output, ok, error, metrics). Chạy trong
    slot của hàng đợi workflow (H6) — 429 khi đầy, 504 khi hết WORKFLOW_MAX_SECONDS.
    Hữu ích để test từng agent riêng lẻ hoặc ghép pipeline thủ công.

POST /workflow/run
    Xếp hàng workflow SDLC 15 bước chạy nền, trả về ngay {workflow_id, status="pending",
    queue_position, message}. Nhận WorkflowRunRequest (user_input, project, rag_enabled,
    rag_top_k, tech_stack).
    Trạng thái chuyển đổi: pending → running → completed | failed | cancelled.

GET  /workflow/{workflow_id}
    Kiểm tra trạng thái hoặc lấy toàn bộ kết quả workflow đã hoàn thành.
    Trả về WorkflowRecord bao gồm step_outputs, completed_steps, artifacts, error,
    queue_position (vị trí hàng đợi khi pending, null nếu không xếp hàng) và cancel_requested.

POST /workflow/{workflow_id}/cancel
    Hủy workflow → 200 {workflow_id, status}. Run đang chờ (pending) bị hủy ngay
    (status="cancelled", không bao giờ chạy); run đang chạy nhận cancel_requested=True và
    dừng sau node hiện tại (status trả về vẫn "running"). 404 nếu id không tồn tại,
    409 nếu workflow đã kết thúc (completed / failed / cancelled).

GET  /workflows
    Liệt kê tối đa 50 workflow gần nhất (?limit= tối đa 500), mới nhất trước.

GET  /workflow/{workflow_id}/artifacts
    Liệt kê metadata của tất cả file artifact đã được trích xuất và lưu vào disk.
    Không trả về nội dung file — dùng endpoint bên dưới để đọc từng file.

GET  /workflow/{workflow_id}/artifacts/{role}/{path}
    Đọc nội dung một file artifact cụ thể dưới dạng text.
    Thêm query param ?download=1 để tải xuống dưới dạng binary.

Vòng đời workflow
-----------------
    POST /workflow/run
        → WorkflowRecord tạo với status=pending, lưu vào SQLite (store.py) và xếp vào
          hàng đợi FIFO (_WorkflowRunQueue) — cả hai trong cùng một lock
        → Worker rảnh lấy run đầu hàng khi còn slot → _run_workflow_task
            → status=running, LangGraph StateGraph.stream() bắt đầu
            → Mỗi node hoàn thành: cập nhật step_outputs, completed_steps, artifacts
              rồi ghi lại record vào SQLite (GET /workflow/{id} thấy tiến trình)
            → Giữa hai node: kiểm tra yêu cầu hủy (C1) rồi ngân sách thời gian (W1)
            → Sau node cuối cùng (clarifier): chạy Clarifier Regen Loop nếu được bật
            → status=completed (failed nếu có lỗi không xử lý được, cancelled nếu bị hủy)
    agent-api khởi động lại giữa chừng → lúc startup (lifespan) mọi run còn
    pending/running bị chuyển sang failed với lỗi "Bị gián đoạn do agent-api khởi động lại".

Hàng đợi (C2) và hủy (C1)
-------------------------
- WORKFLOW_CONCURRENCY (mặc định 1) = số workflow chạy đồng thời = số thread worker.
  Ollama chỉ có một slot và một model nạp sẵn (OLLAMA_MAX_LOADED_MODELS=1) nên chạy
  song song chỉ làm model bị swap liên tục. Run vượt slot nằm "pending" trong hàng đợi
  FIFO; queue_position (1 = chạy kế tiếp) được tính trực tiếp từ hàng đợi lúc đọc nên
  luôn chính xác (không lưu bản cũ vào SQLite).
- Worker là thread daemon riêng (không dùng BackgroundTasks): run đang chờ không chiếm
  thread-pool của endpoint sync, và hàng đợi không phụ thuộc request còn sống hay không.
- Hủy run đang chờ: bỏ khỏi hàng đợi + ghi cancelled ngay — không bao giờ chiếm slot.
  Hủy run đang chạy: đặt cờ; node đang chạy (LLM call) chạy nốt, sau đó workflow dừng.
  Trạng thái cuối được CHỐT dưới lock của hàng đợi: yêu cầu hủy được chấp nhận (200)
  trước thời điểm chốt ⇒ kết quả luôn là cancelled; sau thời điểm chốt ⇒ 409. Không bao
  giờ có run completed bị lật thành cancelled hay run đã hủy vẫn chạy tiếp.

Clarifier Regen Loop
--------------------
Sau khi workflow hoàn tất thành công, _run_workflow_task phân tích §10 của
Clarifier output để tìm danh sách agent cần re-generate. Với mỗi vòng lặp
(tối đa CLARIFIER_REGEN_LOOPS lần):
    1. Re-run từng agent trong danh sách theo thứ tự WORKFLOW_STEPS
    2. Re-run Clarifier với outputs đã cập nhật
    3. Kiểm tra lại §10 — nếu rỗng thì dừng sớm

Concurrency và thread-safety
-----------------------------
- Trạng thái workflow nằm trong SQLite (WorkflowStore, store.py): WAL mode,
  connection-per-call, ghi tuần tự bằng lock — đọc/ghi an toàn giữa các thread.
- get_workflow() dùng double-checked locking: kiểm tra trước lock, kiểm tra lại
  sau lock, đảm bảo LangGraph StateGraph chỉ được compile đúng một lần dù
  nhiều request đến đồng thời lúc khởi động.
- _run_workflow_task chạy trong thread worker của hàng đợi. Task giữ bản
  WorkflowRecord của riêng nó và ghi lại (_persist) sau mỗi thay đổi đáng kể; endpoint
  hủy KHÔNG ghi record đang chạy (chỉ đặt cờ trong hàng đợi) → không ghi đè lẫn nhau.
- Artifact extraction chạy ngay sau mỗi node hoàn thành (non-fatal: exception
  trong extraction chỉ ghi warning log, không dừng workflow).

Bộ nhớ và giới hạn
------------------
- SQLite tại WORKFLOW_DB_PATH giữ tối đa MAX_STORED_WORKFLOWS (500) workflow mới nhất;
  bản ghi đã kết thúc cũ nhất bị xóa trước, run đang chạy không bao giờ bị xóa.
- user_input được sanitize tại boundary: loại bỏ ký tự điều khiển, cắt tại
  _MAX_INPUT_CHARS (10.000) ký tự.
- Mỗi workflow run được ghi vào data/memory/episodic/workflow_runs.jsonl để
  làm seed dữ liệu lịch sử (episodic memory).
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import agent_metrics
import agent_security
import regen
from agents import AGENTS, WORKFLOW_STEPS
from artifacts import ARTIFACT_ROLES as _ARTIFACT_ROLES
from artifacts import extract_and_save as _extract_artifacts
from artifacts import list_artifacts as _list_artifacts
from artifacts import read_artifact as _read_artifact
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator
from resilience import (
    CircuitOpenError,
    RunContext,
    WorkflowCancelled,
    WorkflowDeadlineExceeded,
    WorkflowInterrupted,
    register_run,
    unregister_run,
    use_run,
)
from store import INTERRUPTED_ERROR, MAX_STORED_WORKFLOWS, WorkflowStore
from workflow import (
    OLLAMA_BASE_URL,
    RAG_API_URL,
    RAG_TOP_K,
    SDLCState,
    _parse_clarifier_regen_list,
    get_workflow,
    run_single_step,
)


def _require_env(name: str) -> str:
    """Trả về giá trị biến môi trường *name*.

    Raise RuntimeError nếu biến không tồn tại — đảm bảo service không khởi động
    thiếu cấu hình bắt buộc. Các biến tùy chọn nên dùng os.environ.get() trực tiếp.
    """
    value = os.environ.get(name)
    if value is None:
        raise RuntimeError(
            f"Required environment variable '{name}' is not set")
    return value


LOG_LEVEL = _require_env("LOG_LEVEL")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("agent-api")

_STATIC_DIR = Path(__file__).parent / "static"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r không phải số nguyên — dùng %d.", name, raw, default)
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


# ── Bảo mật (AUTH) — xem agent_security.py ──────────────────────────────────────
# Bearer token bắt buộc cho mọi route trừ GET /health và UI tĩnh. Rỗng → tắt xác thực,
# chỉ hợp lệ khi BIND_ADDR rỗng/loopback (ngược lại từ chối khởi động ngay lúc import).
AGENT_API_TOKEN: str = os.environ.get("AGENT_API_TOKEN", "").strip()
BIND_ADDR: str = os.environ.get("BIND_ADDR", "").strip()
ALLOWED_HOSTS: list[str] = agent_security.parse_allowed_hosts(os.environ.get("ALLOWED_HOSTS"))
# M12: giới hạn kích thước body request (byte); <= 0 = tắt.
MAX_REQUEST_BYTES: int = _env_int("MAX_REQUEST_BYTES", 1024 * 1024)

if not agent_security.check_startup_security(AGENT_API_TOKEN, BIND_ADDR):
    logger.warning(
        "AGENT_API_TOKEN trống — XÁC THỰC BỊ TẮT (chấp nhận vì BIND_ADDR=%r là loopback/rỗng). "
        "Authentication is DISABLED.", BIND_ADDR,
    )

# ── Hàng đợi / giới hạn / resume ───────────────────────────────────────────────
# M12: số run tối đa đang CHỜ trong hàng đợi (workflow + /agent); đầy → 429. 0 = không giới hạn.
_WORKFLOW_MAX_QUEUE: int = _env_int("WORKFLOW_MAX_QUEUE", 20)
# M10: run bị gián đoạn do restart được xếp hàng lại và chạy tiếp (bỏ qua bước đã xong).
_RESUME_ON_RESTART: bool = _env_bool("WORKFLOW_RESUME_ON_RESTART", True)
# Số lần resume tối đa của MỘT run (chống vòng lặp crash → restart → crash...).
_MAX_RESUME_ATTEMPTS: int = _env_int("WORKFLOW_MAX_RESUME_ATTEMPTS", 2)
RESUME_EXHAUSTED_ERROR = "Bị gián đoạn do agent-api khởi động lại — đã hết số lần tự chạy tiếp"
# L5: xoay vòng file episodic workflow_runs.jsonl theo kích thước.
_RUNS_LOG_MAX_BYTES: int = _env_int("WORKFLOW_RUNS_LOG_MAX_BYTES", 5 * 1024 * 1024)
_RUNS_LOG_BACKUPS: int = _env_int("WORKFLOW_RUNS_LOG_BACKUPS", 3)


def _validate_models_on_startup() -> None:
    """A4 — cảnh báo (KHÔNG chặn khởi động) nếu model per-role chưa được pull về Ollama.

    Best-effort: nếu Ollama chưa sẵn sàng (depends_on không gate health) thì bỏ qua.
    """
    import requests  # local import — chỉ cần lúc startup
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        available = {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception as exc:
        logger.warning("A4: bỏ qua kiểm tra model Ollama lúc startup (non-fatal): %s", exc)
        return

    def _present(m: str) -> bool:
        return m in available or f"{m}:latest" in available

    wanted = {cfg.model for cfg in AGENTS.values() if cfg.model}
    missing = sorted(m for m in wanted if not _present(m))
    if missing:
        logger.warning(
            "A4: %d/%d model chưa có trên Ollama — node dùng chúng sẽ fail lúc runtime: %s",
            len(missing), len(wanted), ", ".join(missing),
        )
    else:
        logger.info("A4: tất cả %d model per-role đã sẵn sàng trên Ollama.", len(wanted))


# ── Kho workflow bền vững (SQLite) ──────────────────────────────────────────────

_store: WorkflowStore | None = None
_store_init_lock = threading.Lock()


def _get_store() -> WorkflowStore:
    """Trả về WorkflowStore dùng chung, tạo + init schema ở lần gọi đầu (thread-safe)."""
    global _store
    if _store is None:
        with _store_init_lock:
            if _store is None:
                store = WorkflowStore()
                store.init()
                _store = store
    return _store


def _init_store_and_recover() -> None:
    """Mở SQLite store rồi xử lý run bị bỏ dở bởi process trước.

    WORKFLOW_RESUME_ON_RESTART bật (mặc định, M10): run pending/running được xếp hàng lại
    và chạy tiếp từ bước chưa xong (resume_attempts < WORKFLOW_MAX_RESUME_ATTEMPTS); quá số
    lần → failed. Tắt: mọi run bị đánh dấu failed (INTERRUPTED_ERROR) như cũ.
    Fatal: không mở được DB thì raise để container restart với log rõ ràng.
    """
    store = _get_store()
    if not _RESUME_ON_RESTART:
        store.recover_interrupted(INTERRUPTED_ERROR)
        return
    resumable: list[WorkflowRecord] = []
    for data in store.list_active():
        try:
            record = WorkflowRecord.model_validate(data)
        except Exception as exc:
            logger.warning("Resume: bản ghi %s không hợp lệ (%s) — để recovery đánh dấu failed.",
                           data.get("workflow_id"), exc)
            continue
        if record.resume_attempts >= _MAX_RESUME_ATTEMPTS:
            record.status = WorkflowStatus.failed
            record.error = RESUME_EXHAUSTED_ERROR
            record.current_step = None
            record.completed_at = datetime.now(timezone.utc).isoformat()
            _store_workflow(record)
            agent_metrics.inc_workflow_finished("failed")
            continue
        resumable.append(record)
    # Bản ghi hỏng (không parse được) vẫn bị đánh dấu failed; run resume được giữ nguyên.
    store.recover_interrupted(INTERRUPTED_ERROR, keep={r.workflow_id for r in resumable})
    queue = _get_run_queue()
    for record in resumable:
        record.resume_attempts += 1
        record.status = WorkflowStatus.pending
        record.cancel_requested = False
        record.current_step = None
        req = _request_from_record(record)
        with queue.lock:
            _store_workflow(record)
            queue.submit(record.workflow_id, req, force=True)
        logger.warning("Resume: workflow %s được xếp hàng chạy tiếp (lần %d/%d, đã xong %d bước).",
                       record.workflow_id, record.resume_attempts, _MAX_RESUME_ATTEMPTS,
                       len(record.completed_steps))


def _request_from_record(record: "WorkflowRecord") -> "WorkflowRunRequest":
    """Dựng lại WorkflowRunRequest từ record đã lưu (resume) — không qua validator độ dài."""
    return WorkflowRunRequest.model_construct(
        user_input=record.user_input,
        project=record.project,
        rag_enabled=record.rag_enabled,
        rag_top_k=record.rag_top_k,
        tech_stack=record.tech_stack,
    )


def _warn_unwritable_data_dirs() -> None:
    """L8: container chạy bằng uid 10001 — bind-mount ./data/memory, ./data/artifacts mà thư
    mục trên host thuộc root (Docker tự tạo) thì SQLite/artifact lỗi khó hiểu. Báo rõ cách sửa."""
    for env_name, default in (("MEMORY_DIR", "/data/memory"), ("ARTIFACT_DIR", "/data/artifacts")):
        path = os.environ.get(env_name, default)
        if os.path.isdir(path) and not os.access(path, os.W_OK | os.X_OK):
            logger.error(
                "%s=%s không ghi được bởi uid=%s. Trên host chạy: "
                "sudo chown -R 10001:10001 data/memory data/artifacts (README mục 6, Bước 2).",
                env_name, path, os.getuid() if hasattr(os, "getuid") else "?",
            )


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Startup: kiểm tra model Ollama (non-fatal) → quyền ghi volume → init SQLite store → resume."""
    _validate_models_on_startup()
    _warn_unwritable_data_dirs()
    _init_store_and_recover()
    yield


app = FastAPI(
    title="rag-agent-platform - Bộ điều phối SDLC Agent",
    version="1.0.0",
    lifespan=_lifespan,
)
# Thứ tự (ngoài → trong): TrustedHost → Bearer auth → giới hạn body → app. Middleware đọc
# cấu hình module-level MỖI request (test / vận hành đổi được lúc chạy).
app.add_middleware(agent_security.BodySizeLimitMiddleware, max_bytes=lambda: MAX_REQUEST_BYTES)
app.add_middleware(agent_security.BearerAuthMiddleware, token=lambda: AGENT_API_TOKEN)
app.add_middleware(agent_security.TrustedHostMiddleware, allowed_hosts=lambda: ALLOWED_HOSTS)
# File tĩnh của UI (static/vendor/<lib> → /ui/static/vendor/<lib>). /ui và /ui/ vẫn trả
# workflow.html qua route riêng bên dưới. Không cần token (trang UI tự gửi Bearer).
app.mount("/ui/static", StaticFiles(directory=_STATIC_DIR), name="ui-static")


# ── Models Pydantic cho Request và Response (M12: giới hạn độ dài mọi field) ──────

# Giới hạn kích thước request (M12). user_input vẫn bị _sanitize_input cắt còn 10.000 ký tự.
_MAX_USER_INPUT = 20_000
_MAX_PROJECT = 128
_MAX_EXTRA_CONTEXT = 20_000
_MAX_STACK_ITEMS = 30
_MAX_STACK_ITEM = 64
_MAX_PREV_OUTPUTS = 20
_MAX_PREV_OUTPUT = 50_000

StackItem = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=_MAX_STACK_ITEM)]
RoleKey = Annotated[str, StringConstraints(max_length=32)]
PrevOutput = Annotated[str, StringConstraints(max_length=_MAX_PREV_OUTPUT)]


def _strip_text(value: Any) -> Any:
    """L7: bỏ khoảng trắng đầu/cuối TRƯỚC kiểm tra min_length (chỉ khoảng trắng → 422)."""
    return value.strip() if isinstance(value, str) else value


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


class AgentStepRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=_MAX_USER_INPUT,
                            description="Mục tiêu kinh doanh hoặc context đầu vào cho agent")
    project: str | None = Field(
        None, max_length=_MAX_PROJECT, description="RAG project filter (ví dụ: 'yanlib')")
    extra_context: str | None = Field(
        None, max_length=_MAX_EXTRA_CONTEXT, description="Context bổ sung để chèn vào")
    prev_outputs: dict[RoleKey, PrevOutput] | None = Field(
        None, max_length=_MAX_PREV_OUTPUTS,
        description="Output của các bước trước để chèn vào context (role → text)",
    )
    tech_stack: list[StackItem] | None = Field(
        None, max_length=_MAX_STACK_ITEMS,
        description="Danh sách tech stack bắt buộc. Ví dụ: ['nestjs', 'reactjs', 'mongodb']")
    rag_enabled: bool = Field(
        True, description="Có query RAG knowledge base không")
    rag_top_k: int = Field(RAG_TOP_K, ge=1, le=20)

    _strip_input = field_validator("user_input", mode="before")(_strip_text)
    _strip_optional = field_validator("project", "extra_context", mode="before")(_blank_to_none)


class AgentStepResponse(BaseModel):
    role: str
    name: str
    model: str
    output: str
    # Bổ sung (P4/M14): trạng thái có kiểu + metric của bước.
    ok: bool = True
    error: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class WorkflowRunRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=_MAX_USER_INPUT,
                            description="Mục tiêu kinh doanh / ý tưởng project để chạy qua SDLC")
    project: str | None = Field(
        None, max_length=_MAX_PROJECT, description="RAG project filter (ví dụ: 'yanlib')")
    rag_enabled: bool = Field(True)
    rag_top_k: int = Field(RAG_TOP_K, ge=1, le=20)
    tech_stack: list[StackItem] | None = Field(
        None,
        max_length=_MAX_STACK_ITEMS,
        description=(
            "Danh sách tech stack bắt buộc (ngôn ngữ, framework, DB, infra). "
            "Ví dụ: ['nestjs', 'reactjs', 'mongodb', 'k8s', 'react native']."
        ),
    )

    _strip_input = field_validator("user_input", mode="before")(_strip_text)
    _strip_optional = field_validator("project", mode="before")(_blank_to_none)


class WorkflowStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    # C1: bị hủy theo yêu cầu (POST /workflow/{id}/cancel) — trạng thái kết thúc.
    cancelled = "cancelled"


# Trạng thái kết thúc: không đổi nữa, POST /workflow/{id}/cancel trả 409.
_TERMINAL_STATUSES = frozenset({WorkflowStatus.completed, WorkflowStatus.failed, WorkflowStatus.cancelled})
# Lỗi gán cho run bị hủy (cả lúc đang chờ lẫn đang chạy).
CANCELLED_ERROR = "Đã hủy theo yêu cầu người dùng"
# Lỗi gán cho run mà worker không đọc được record (lỗi SQLite / dữ liệu hỏng) — không node nào chạy.
UNLOADABLE_ERROR = "Không đọc được bản ghi workflow từ store — workflow không được chạy"
# Lỗi gán cho run thoát bất thường (BaseException lọt qua `except Exception` của runner).
ABORTED_ERROR = "Workflow dừng bất thường do lỗi hệ thống"
# P4: circuit breaker mở (lỗi hạ tầng LLM liên tiếp) → workflow failed với lỗi này + chi tiết.
CIRCUIT_OPEN_ERROR = "Workflow dừng: Ollama lỗi hạ tầng liên tiếp (circuit breaker mở)"


class WorkflowRecord(BaseModel):
    workflow_id: str
    status: WorkflowStatus
    project: str | None
    user_input: str
    tech_stack: list[str] | None = None
    step_outputs: dict[str, str] = Field(default_factory=dict)
    completed_steps: list[str] = Field(default_factory=list)
    # W6: các bước chạy xong nhưng thất bại (step_meta ok=False / output [LỖI ...]).
    failed_steps: list[str] = Field(default_factory=list)
    error: str | None = None
    artifacts: dict[str, list] = Field(default_factory=dict)
    created_at: str
    completed_at: str | None = None
    # C2: vị trí trong hàng đợi khi đang pending (1 = chạy kế tiếp); tính lúc GET.
    queue_position: int | None = None
    # C1: đã có yêu cầu hủy cho run đang chạy — dừng sau node hiện tại.
    cancel_requested: bool = False
    # ── Bổ sung (tương thích ngược — chỉ thêm field) ────────────────────────────
    # M14: metric từng bước {role: {model, duration_s, prompt_eval_count, eval_count, retries, ...}}.
    step_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # P4: lỗi có kiểu của từng bước thất bại {role: error}.
    step_errors: dict[str, str] = Field(default_factory=dict)
    # M14: kết quả static check của file sinh ra {role: [finding...]}.
    static_checks: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    # M11: bước có output dựa trên input cũ (phụ thuộc role đã regen nhưng không được chạy lại).
    stale_steps: list[str] = Field(default_factory=list)
    # Bước đang chạy (None khi chờ / đã kết thúc).
    current_step: str | None = None
    # Tăng mỗi lần ghi store — ETag của GET /workflow/{id}/status dựa vào đây.
    revision: int = 0
    # M10: số lần đã tự chạy tiếp sau restart.
    resume_attempts: int = 0
    # Tham số run (để resume dựng lại request).
    rag_enabled: bool = True
    rag_top_k: int = RAG_TOP_K


# Số workflow tối đa GET /workflows trả về mặc định (UI render mọi dòng).
_LIST_DEFAULT_LIMIT = 50
# Số vòng lặp Clarifier re-generation tối đa. 0 = tắt toàn bộ tính năng.
_CLARIFIER_REGEN_LOOPS: int = int(os.environ.get("CLARIFIER_REGEN_LOOPS", "1"))
# W1/M9: ngân sách thời gian tổng cho một workflow (giây). Mặc định 7.200 (2 giờ); đặt
# tường minh 0 = không giới hạn. Được kiểm tra giữa các node VÀ giữa các file/lời gọi LLM
# trong node (RunContext): hết giờ → node coding dừng với output một phần.
_WORKFLOW_MAX_SECONDS: int = _env_int("WORKFLOW_MAX_SECONDS", 7200)


def _concurrency_from_env() -> int:
    """C2 — số workflow chạy đồng thời từ env WORKFLOW_CONCURRENCY (rỗng/không đặt → 1)."""
    raw = os.environ.get("WORKFLOW_CONCURRENCY", "").strip()
    if not raw:
        return 1
    try:
        value = int(raw)
    except ValueError:
        logger.warning("WORKFLOW_CONCURRENCY=%r không phải số nguyên — dùng 1.", raw)
        return 1
    if value < 1:
        logger.warning("WORKFLOW_CONCURRENCY=%d < 1 — dùng 1.", value)
        return 1
    return value


_WORKFLOW_CONCURRENCY: int = _concurrency_from_env()


# ── Hàng đợi workflow (C2) + hủy (C1) + /agent (H6) ────────────────────────────

class QueueFullError(RuntimeError):
    """Hàng đợi đã đủ WORKFLOW_MAX_QUEUE run đang chờ (→ HTTP 429)."""


class _SingleStepJob:
    """H6 — một lời gọi POST /agent/{role} chạy trong slot của hàng đợi (chung với workflow).

    Kết quả trả qua *future*. *ctx* mang cờ hủy (client ngắt kết nối) + hạn chót.
    """

    def __init__(self, fn: Callable[[], Any], ctx: RunContext) -> None:
        self.fn = fn
        self.ctx = ctx
        self.future: Future[Any] = Future()

    def run(self) -> None:
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            with use_run(self.ctx):
                self.ctx.check()
                result = self.fn()
        except BaseException as exc:  # noqa: BLE001 — chuyển mọi lỗi (kể cả tín hiệu dừng) cho endpoint
            self.future.set_exception(exc)
        else:
            self.future.set_result(result)


class _ActiveRun:
    """Trạng thái của một run đang giữ slot — chỉ đọc/ghi dưới lock của hàng đợi."""

    __slots__ = ("cancel_event", "cancel_requested", "decided")

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self.cancel_requested = False  # C1: đã có yêu cầu hủy
        self.decided = False  # đã chốt trạng thái cuối → yêu cầu hủy mới bị từ chối (409)
        # M9: sự kiện hủy truyền vào RunContext — node / vòng sinh file thấy NGAY khi hủy.
        self.cancel_event = cancel_event or threading.Event()


_Runner = Callable[[str, WorkflowRunRequest, "_WorkflowRunQueue"], None]


class _WorkflowRunQueue:
    """Hàng đợi FIFO + slot chạy (C2), cờ hủy (C1), giới hạn độ dài (M12); một lock.

    - ``concurrency`` thread worker daemon (tạo lười ở lần ``submit`` đầu) lấy job ĐẦU hàng
      khi còn slot rồi trả slot trong ``finally``. Job là workflow (``runner(workflow_id,
      req, queue)``) hoặc ``_SingleStepJob`` của POST /agent/{role} (H6) — cả hai chung slot
      Ollama nên không bao giờ chạy song song quá ``concurrency``.
    - ``max_waiting`` > 0: ``submit`` raise QueueFullError khi số job đang chờ đã đạt giới
      hạn (``force=True`` bỏ qua — dùng cho resume lúc khởi động).

    Trạng thái của một id (``state()``): "waiting" | "running" | "finishing" | None.
    """

    def __init__(self, concurrency: int, runner: _Runner, max_waiting: int = 0) -> None:
        self.concurrency = max(1, int(concurrency))
        self.max_waiting = max(0, int(max_waiting))
        self._runner = runner
        self._cond = threading.Condition()
        self._waiting: deque[tuple[str, Any]] = deque()
        self._active: dict[str, _ActiveRun] = {}
        self._workers: list[threading.Thread] = []
        self._closed = False

    @property
    def lock(self) -> threading.Condition:
        """Lock của hàng đợi (re-entrant) — giữ khi cần ghép thao tác hàng đợi + SQLite."""
        return self._cond

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    # ── Xếp hàng + worker ─────────────────────────────────────────────────────

    def submit(self, workflow_id: str, req: Any, *, force: bool = False) -> int | None:
        """Thêm job vào cuối hàng; trả queue_position ngay sau khi xếp (None = chạy ngay).

        Raise QueueFullError khi hàng đợi đầy (trừ khi *force*).
        """
        with self._cond:
            if self._closed:
                raise RuntimeError("Hàng đợi workflow đã đóng")
            if not force and self.max_waiting and self._queued_locked() >= self.max_waiting:
                raise QueueFullError(f"Hàng đợi đầy ({self.max_waiting} job đang chờ)")
            self._waiting.append((workflow_id, req))
            while len(self._workers) < self.concurrency:
                worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"workflow-worker-{len(self._workers) + 1}",
                    daemon=True,
                )
                self._workers.append(worker)
                worker.start()  # worker chờ lock tới khi submit trả về
            self._cond.notify_all()
            return self._position_locked(workflow_id)

    def _queued_locked(self) -> int:
        """Số job thực sự phải chờ (trừ phần sẽ lấy ngay slot đang rảnh)."""
        free_slots = max(0, self.concurrency - len(self._active))
        return max(0, len(self._waiting) - free_slots)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not (self._waiting and len(self._active) < self.concurrency):
                    self._cond.wait()
                if self._closed:
                    return
                job_id, payload = self._waiting.popleft()
                cancel_event = payload.ctx.cancel_event if isinstance(payload, _SingleStepJob) else None
                self._active[job_id] = _ActiveRun(cancel_event)
                self._cond.notify_all()
            try:
                if isinstance(payload, _SingleStepJob):
                    payload.run()
                else:
                    self._runner(job_id, payload, self)
            except BaseException:  # worker không được chết — mất worker = mất slot vĩnh viễn
                logger.exception("Job %s: lỗi không xử lý được trong worker hàng đợi", job_id)
            finally:
                with self._cond:
                    self._active.pop(job_id, None)
                    self._cond.notify_all()

    def close(self, timeout: float | None = None) -> bool:
        """Đóng hàng đợi: worker rảnh thoát ngay, worker đang chạy thoát sau job hiện tại;
        job còn chờ KHÔNG được chạy. Trả True nếu mọi worker đã thoát (dùng cho test)."""
        with self._cond:
            self._closed = True
            for _, payload in self._waiting:
                if isinstance(payload, _SingleStepJob):
                    payload.future.cancel()
            self._cond.notify_all()
            workers = list(self._workers)
        deadline = None if timeout is None else time.monotonic() + timeout
        for worker in workers:
            worker.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        return not any(worker.is_alive() for worker in workers)

    # ── Truy vấn ──────────────────────────────────────────────────────────────

    def state(self, workflow_id: str) -> str | None:
        """"waiting" | "running" | "finishing" | None — xem docstring của lớp."""
        with self._cond:
            if any(wid == workflow_id for wid, _ in self._waiting):
                return "waiting"
            run = self._active.get(workflow_id)
            if run is None:
                return None
            return "finishing" if run.decided else "running"

    def _position_locked(self, workflow_id: str) -> int | None:
        for idx, (wid, _) in enumerate(self._waiting):
            if wid == workflow_id:
                free_slots = max(0, self.concurrency - len(self._active))
                position = idx + 1 - free_slots
                return position if position > 0 else None
        return None

    def live_state(self, workflow_id: str) -> tuple[int | None, bool]:
        """(queue_position, cancel_requested) hiện tại — một snapshot nhất quán."""
        with self._cond:
            run = self._active.get(workflow_id)
            return self._position_locked(workflow_id), bool(run and run.cancel_requested)

    def depth(self) -> tuple[int, int]:
        """(số job đang chờ, số job đang chạy) — cho metric."""
        with self._cond:
            return len(self._waiting), len(self._active)

    def cancel_event(self, workflow_id: str) -> threading.Event | None:
        with self._cond:
            run = self._active.get(workflow_id)
            return run.cancel_event if run else None

    # ── Hủy ───────────────────────────────────────────────────────────────────

    def remove_waiting(self, workflow_id: str) -> bool:
        """Bỏ job khỏi hàng đợi (hủy khi đang chờ) — job sẽ không bao giờ nhận slot."""
        with self._cond:
            for idx, (wid, payload) in enumerate(self._waiting):
                if wid == workflow_id:
                    del self._waiting[idx]
                    if isinstance(payload, _SingleStepJob):
                        payload.future.cancel()
                    self._cond.notify_all()
                    return True
            return False

    def request_cancel(self, workflow_id: str) -> bool:
        """Đặt cờ hủy (và cancel_event) cho run đang chạy chưa chốt; False nếu không áp dụng."""
        with self._cond:
            run = self._active.get(workflow_id)
            if run is None or run.decided:
                return False
            run.cancel_requested = True
            run.cancel_event.set()
            return True

    def is_cancel_requested(self, workflow_id: str) -> bool:
        with self._cond:
            run = self._active.get(workflow_id)
            return bool(run and run.cancel_requested)

    def decide(self, workflow_id: str) -> bool:
        """Chốt trạng thái cuối của run đang chạy; True nếu đã có yêu cầu hủy."""
        with self._cond:
            run = self._active.get(workflow_id)
            if run is None:
                return False
            run.decided = True
            return run.cancel_requested


_run_queue: _WorkflowRunQueue | None = None
_run_queue_lock = threading.Lock()


def _get_run_queue() -> _WorkflowRunQueue:
    """Hàng đợi dùng chung, tạo lười với _WORKFLOW_CONCURRENCY slot (thread-safe)."""
    global _run_queue
    queue = _run_queue
    if queue is None or queue.closed:
        with _run_queue_lock:
            if _run_queue is None or _run_queue.closed:
                # Lambda → tra _run_workflow_task lúc chạy (test patch được).
                _run_queue = _WorkflowRunQueue(
                    _WORKFLOW_CONCURRENCY,
                    lambda wid, req, q: _run_workflow_task(wid, req, q),
                    max_waiting=_WORKFLOW_MAX_QUEUE,
                )
            queue = _run_queue
    return queue

# ── Đường dẫn bộ nhớ episodic và giới hạn input ────────────────────────────

MEMORY_DIR: str = os.environ.get("MEMORY_DIR", "/data/memory")
_MAX_INPUT_CHARS: int = 10_000  # Giới hạn 10.000 ký tự để phòng chống context overflow và DoS.


def _sanitize_input(text: str) -> str:
    """Sanitize input người dùng tại system boundary trước khi đưa vào LLM context.

    Hai bước xử lý:
    1. Loại bỏ ký tự điều khiển (control characters) ngoại trừ newline, carriage return
       và tab — ngăn chặn injection qua ANSI escape hay null bytes.
    2. Cắt ngắn tại _MAX_INPUT_CHARS (10.000) nếu input vượt quá — tránh overflow
       context window của model và chống DoS qua input khổng lồ.
    """
    sanitized = "".join(ch for ch in text if ch >= " " or ch in "\n\r\t")
    if len(sanitized) > _MAX_INPUT_CHARS:
        logger.warning(
            "Input truncated from %d to %d chars", len(sanitized), _MAX_INPUT_CHARS
        )
        sanitized = sanitized[:_MAX_INPUT_CHARS]
    return sanitized.strip()




# ── workflow_id ────────────────────────────────────────────────────────────────
# L5: id hợp lệ cho tra cứu store (uuid4 do server sinh; id ngắn chữ-số chỉ có trong dữ
# liệu cũ / test). Đọc disk (episodic JSONL, artifact) để dựng lại run cũ CHỈ với UUID
# chuẩn → id rác trả 404 ngay, không quét file.
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def _is_valid_id(workflow_id: str) -> bool:
    return bool(_ID_RE.match(workflow_id))


def _is_uuid(workflow_id: str) -> bool:
    return bool(_UUID_RE.match(workflow_id))


def _require_valid_id(workflow_id: str) -> None:
    if not _is_valid_id(workflow_id):
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id[:80]}' không tìm thấy.")


# ── Episodic log (JSONL, xoay vòng theo kích thước — L5) ─────────────────────────

_runs_log_lock = threading.Lock()


def _runs_log_path() -> Path:
    return Path(MEMORY_DIR) / "episodic" / "workflow_runs.jsonl"


def _runs_log_files() -> list[Path]:
    """File log hiện tại + các bản xoay vòng, MỚI NHẤT trước."""
    path = _runs_log_path()
    return [path, *(path.with_name(f"{path.name}.{i}") for i in range(1, max(0, _RUNS_LOG_BACKUPS) + 1))]


def _rotate_runs_log_locked(path: Path) -> None:
    """Xoay vòng khi file >= WORKFLOW_RUNS_LOG_MAX_BYTES: .jsonl → .1 → .2 ... (giữ N bản)."""
    if _RUNS_LOG_MAX_BYTES <= 0 or not path.exists() or path.stat().st_size < _RUNS_LOG_MAX_BYTES:
        return
    if _RUNS_LOG_BACKUPS <= 0:
        path.unlink()
        return
    for i in range(_RUNS_LOG_BACKUPS - 1, 0, -1):
        src = path.with_name(f"{path.name}.{i}")
        if src.exists():
            src.replace(path.with_name(f"{path.name}.{i + 1}"))
    path.replace(path.with_name(f"{path.name}.1"))


def _log_workflow_run(
    workflow_id: str,
    project: str | None,
    user_input: str,
    completed_steps: list[str],
    status: str,
    error: str | None,
    duration_seconds: float,
) -> None:
    """Ghi một dòng JSONL (episodic memory) khi run KẾT THÚC. Non-fatal."""
    try:
        log_file = _runs_log_path()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "workflow_id": workflow_id,
            "project": project,
            "user_input": user_input[:500],
            "completed_steps": completed_steps,
            "steps_count": len(completed_steps),
            "status": status,
            "error": error,
            "duration_seconds": round(duration_seconds, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with _runs_log_lock:
            _rotate_runs_log_locked(log_file)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.debug("Workflow run logged: %s", workflow_id)
    except Exception as exc:
        logger.warning("Workflow run logging failed (non-fatal): %s", exc)


def _find_logged_run(workflow_id: str) -> dict | None:
    """Dòng JSONL MỚI NHẤT của *workflow_id*: đọc file mới nhất trước, từ cuối lên, dừng ở
    dòng khớp đầu tiên (không parse JSON dòng không chứa id). File bị giới hạn kích thước."""
    needle = f'"{workflow_id}"'
    for log_file in _runs_log_files():
        try:
            if not log_file.exists():
                continue
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception as exc:
            logger.warning("W2: đọc episodic log %s thất bại (non-fatal): %s", log_file, exc)
            continue
        for line in reversed(lines):
            if needle not in line:
                continue
            try:
                entry = json.loads(line)
            except Exception:
                continue
            if isinstance(entry, dict) and entry.get("workflow_id") == workflow_id:
                return entry
    return None


def _store_workflow(record: WorkflowRecord) -> None:
    """Lưu (upsert) *record* vào SQLite store (tăng revision); retention do store áp dụng."""
    record.revision += 1
    _get_store().save(record.model_dump(mode="json"))




def _persist(record: WorkflowRecord) -> None:
    """Ghi lại *record* từ background task — non-fatal (lỗi DB không được làm hỏng workflow).

    Nếu ghi thất bại, GET /workflow/{id} tạm thấy trạng thái cũ; lần ghi sau (hoặc recovery
    lúc restart) sẽ đồng bộ lại.
    """
    try:
        _store_workflow(record)
    except Exception as exc:
        logger.warning("Ghi workflow %s vào store thất bại (non-fatal): %s", record.workflow_id, exc)


# Ghi trạng thái cuối: thử lại vài lần (lỗi SQLite thường thoáng qua — "database is
# locked", đĩa đầy tạm thời) trước khi bỏ cuộc. Trong lúc thử lại run vẫn ở trạng thái
# "finishing" của hàng đợi → POST /cancel trả 409 thay vì coi record "running" cũ là mồ côi.
_FINAL_PERSIST_DELAYS: tuple[float, ...] = (0.25, 1.0)


def _persist_final(record: WorkflowRecord) -> None:
    """Như _persist nhưng thử lại theo _FINAL_PERSIST_DELAYS — dùng khi chốt trạng thái cuối.

    Nếu vẫn thất bại, record trong store giữ trạng thái pending/running cũ; recovery lúc
    agent-api khởi động lại sẽ đánh dấu failed (store.INTERRUPTED_ERROR).
    """
    for delay in (*_FINAL_PERSIST_DELAYS, None):
        try:
            _store_workflow(record)
            return
        except Exception as exc:
            if delay is None:
                logger.error(
                    "Ghi trạng thái cuối của workflow %s thất bại sau %d lần thử: %s",
                    record.workflow_id, len(_FINAL_PERSIST_DELAYS) + 1, exc,
                )
                return
            logger.warning(
                "Ghi trạng thái cuối của workflow %s thất bại (%s) — thử lại sau %.2fs.",
                record.workflow_id, exc, delay,
            )
            time.sleep(delay)


def _load_workflow(workflow_id: str) -> WorkflowRecord | None:
    """Đọc WorkflowRecord từ SQLite store; None nếu không có hoặc dữ liệu không hợp lệ."""
    data = _get_store().get(workflow_id)
    if data is None:
        return None
    try:
        return WorkflowRecord.model_validate(data)
    except Exception as exc:
        logger.warning("Bản ghi workflow %s không hợp lệ (bỏ qua): %s", workflow_id, exc)
        return None




def _reconstruct_from_disk(workflow_id: str) -> WorkflowRecord | None:
    """W2 — fallback: dựng lại WorkflowRecord từ disk cho run cũ KHÔNG có trong SQLite store.

    Chỉ với workflow_id là UUID chuẩn (L5 — id khác trả None ngay, không đọc disk). Nguồn:
    episodic JSONL (dòng mới nhất, đọc ngược) + artifacts trên disk (_output.md → step_outputs).
    Có artifact mà không có dòng JSONL ⇒ run chết giữa chừng ⇒ failed + INTERRUPTED_ERROR.
    """
    if not _is_uuid(workflow_id):
        return None
    disk_arts = _list_artifacts(workflow_id)
    meta = _find_logged_run(workflow_id)
    if not disk_arts and not meta:
        return None

    step_outputs: dict[str, str] = {}
    for role in disk_arts:
        res = _read_artifact(workflow_id, role, "_output.md")
        if res:
            step_outputs[role] = res[0]

    now_iso = datetime.now(timezone.utc).isoformat()
    if meta is None:
        return WorkflowRecord(
            workflow_id=workflow_id,
            status=WorkflowStatus.failed,
            project=None,
            user_input="",
            step_outputs=step_outputs,
            completed_steps=list(disk_arts.keys()),
            error=INTERRUPTED_ERROR,
            artifacts=disk_arts,
            created_at=now_iso,
            completed_at=None,
        )

    try:
        status = WorkflowStatus(meta.get("status", "failed"))
    except ValueError:
        status = WorkflowStatus.failed
    if status in (WorkflowStatus.pending, WorkflowStatus.running):
        status = WorkflowStatus.failed
    return WorkflowRecord(
        workflow_id=workflow_id,
        status=status,
        project=meta.get("project"),
        user_input=meta.get("user_input", ""),
        step_outputs=step_outputs,
        completed_steps=meta.get("completed_steps", list(disk_arts.keys())),
        error=meta.get("error"),
        artifacts=disk_arts,
        created_at=meta.get("timestamp", now_iso),
        completed_at=meta.get("timestamp"),
    )


# ── Task chạy toàn bộ SDLC workflow (trong thread worker của hàng đợi) ─────────────────────
def _mark_cancelled(record: WorkflowRecord) -> None:
    """Đưa *record* về trạng thái kết thúc cancelled (C1)."""
    record.status = WorkflowStatus.cancelled
    record.cancel_requested = True
    record.queue_position = None
    record.error = CANCELLED_ERROR
    record.completed_at = datetime.now(timezone.utc).isoformat()


def _finish_unloadable_run(workflow_id: str, req: WorkflowRunRequest, queue: _WorkflowRunQueue) -> None:
    """Chốt trạng thái cuối cho run mà worker không đọc được record — không node nào chạy.

    Không để run kẹt "pending" mãi mãi (UI / Open WebUI poll vô hạn, yêu cầu hủy đã trả 200
    không bao giờ thành cancelled): dựng record tối thiểu từ *req*, chốt bằng queue.decide()
    như run thường (đã có yêu cầu hủy ⇒ cancelled, ngược lại failed với UNLOADABLE_ERROR),
    rồi ghi best-effort vào store và JSONL.
    """
    now = datetime.now(timezone.utc).isoformat()
    record = WorkflowRecord(
        workflow_id=workflow_id,
        status=WorkflowStatus.failed,
        project=req.project,
        user_input=_sanitize_input(req.user_input),
        tech_stack=req.tech_stack,
        error=UNLOADABLE_ERROR,
        created_at=now,
        completed_at=now,
    )
    if queue.decide(workflow_id):
        _mark_cancelled(record)
    _persist_final(record)
    _log_workflow_run(
        workflow_id=workflow_id,
        project=record.project,
        user_input=record.user_input,
        completed_steps=record.completed_steps,
        status=record.status.value,
        error=record.error,
        duration_seconds=0.0,
    )




def _summarize_errors(node_errors: dict[str, str]) -> str | None:
    return "; ".join(list(node_errors.values())[:5]) or None


def _next_role(after: str | None, skip: set[str] | frozenset[str] = frozenset()) -> str | None:
    """Role kế tiếp trong pipeline sau *after* (bỏ qua *skip*) — cho record.current_step."""
    start = WORKFLOW_STEPS.index(after) + 1 if after in WORKFLOW_STEPS else 0
    return next((r for r in WORKFLOW_STEPS[start:] if r not in skip), None)


def _apply_node_update(
    record: WorkflowRecord, node_name: str, node_output: dict, node_errors: dict[str, str],
) -> None:
    """Gộp update của một node vào *record* (output, thất bại có kiểu, metric, artifact)."""
    meta_map = node_output.get("step_meta") or {}
    outputs = node_output.get("step_outputs") or {}
    record.step_outputs.update(outputs)
    for role, out in outputs.items():
        raw_meta = meta_map.get(role) if isinstance(meta_map, dict) else None
        meta = raw_meta if isinstance(raw_meta, dict) else None
        # P4: thất bại xác định bởi step_meta.ok; thiếu meta (graph cũ / test) → tiền tố [LỖI.
        failed = (meta.get("ok") is False) if meta is not None else bool(out) and out.startswith("[LỖI")
        if meta is not None:
            if meta.get("metrics"):
                record.step_metrics[role] = dict(meta["metrics"])
            if isinstance(meta.get("static_checks"), list):
                record.static_checks[role] = meta["static_checks"]
        if failed:
            if role not in record.failed_steps:
                record.failed_steps.append(role)
            err = (meta or {}).get("error") or (out.splitlines()[0][:300] if out else "step failed")
            record.step_errors[role] = str(err)
            continue
        if role in record.failed_steps:  # resume: bước lỗi lần trước nay chạy lại thành công
            record.failed_steps.remove(role)
        record.step_errors.pop(role, None)
        node_errors.pop(role, None)
        if role in _ARTIFACT_ROLES and out and not (meta or {}).get("resumed"):
            arts = _extract_artifacts(role, out, record.workflow_id)
            if arts:
                record.artifacts[role] = arts
    if "completed_steps" in node_output:
        record.completed_steps = list(dict.fromkeys(record.completed_steps + node_output["completed_steps"]))
    if node_output.get("error"):
        node_errors[node_name] = str(node_output["error"])
    last = next(reversed(outputs), None) if outputs else node_name
    record.current_step = _next_role(last)


def _run_workflow_task(workflow_id: str, req: WorkflowRunRequest, queue: _WorkflowRunQueue) -> None:
    """Thực thi SDLC LangGraph workflow và cập nhật WorkflowRecord (trong worker của hàng đợi).

    - Task giữ bản WorkflowRecord riêng và là nơi DUY NHẤT ghi record cho tới khi kết thúc;
      ghi lại sau mỗi node / bước regen (_persist) → GET /workflow/{id} thấy tiến trình.
    - M9: RunContext (cancel_event của hàng đợi + hạn chót WORKFLOW_MAX_SECONDS + circuit
      breaker) được đăng ký theo run_id; node tra lại qua state["run_id"] và kiểm tra giữa
      các file / lời gọi LLM. Tín hiệu dừng thoát khỏi graph.stream():
        WorkflowCancelled → cancelled; WorkflowDeadlineExceeded → completed + "[Timeout ...]";
        CircuitOpenError → failed (CIRCUIT_OPEN_ERROR + chi tiết).
      Ngoài ra W1 vẫn kiểm tra ngân sách giữa hai node (không mất output node vừa xong).
    - M10: record đã có completed_steps (resume sau restart) → output đã lưu được nạp vào
      state và các bước đã xong thành công nằm trong skip_roles (không gọi lại LLM).
    - Hủy (C1): trạng thái cuối được chốt bằng queue.decide() dưới lock — yêu cầu hủy được
      chấp nhận trước thời điểm đó luôn cho kết quả cancelled.
    """
    try:
        record = _load_workflow(workflow_id)
    except Exception:
        logger.exception("Workflow %s: không đọc được record từ store", workflow_id)
        record = None
    if record is None:
        logger.warning("Workflow %s: không có record hợp lệ trong store — không chạy, chốt failed.", workflow_id)
        _finish_unloadable_run(workflow_id, req, queue)
        return
    if record.status in _TERMINAL_STATUSES:
        logger.warning(
            "Workflow %s đã kết thúc (status=%s) — bỏ qua, không chạy.", workflow_id, record.status.value
        )
        return

    def _cancel_requested() -> bool:
        return queue.is_cancel_requested(workflow_id)

    sanitized_input = record.user_input
    ctx = RunContext.with_budget(
        workflow_id, float(_WORKFLOW_MAX_SECONDS), queue.cancel_event(workflow_id) or threading.Event(),
    )
    register_run(ctx)

    skip_roles = [
        r for r in record.completed_steps if r in record.step_outputs and r not in record.failed_steps
    ]
    initial_state: SDLCState = {
        "project": req.project,
        "user_input": sanitized_input,
        "tech_stack": req.tech_stack,
        "rag_enabled": req.rag_enabled,
        "rag_top_k": req.rag_top_k,
        "rag_api_url": RAG_API_URL,
        "ollama_base_url": OLLAMA_BASE_URL,
        "step_outputs": dict(record.step_outputs) if skip_roles else {},
        "step_meta": {},
        "completed_steps": [],
        "error": None,
        "run_id": workflow_id,
        "skip_roles": skip_roles,
    }
    if skip_roles:
        logger.info("Workflow %s: resume — bỏ qua %d bước đã xong: %s", workflow_id, len(skip_roles), skip_roles)

    _start = time.monotonic()
    try:
        # role → tóm tắt lỗi của node (thứ tự chạy). Resume: lỗi cũ của bước còn failed.
        _node_errors: dict[str, str] = {
            r: f"Bước '{r}' thất bại: {e}" for r, e in record.step_errors.items() if r in record.failed_steps
        }
        _timed_out = False
        _circuit_error: str | None = None
        _cancelled = _cancel_requested()
        if _cancelled:
            logger.info("Workflow %s bị hủy ngay khi nhận slot — không chạy node nào.", workflow_id)
        else:
            record.status = WorkflowStatus.running
            record.current_step = _next_role(None, set(skip_roles))
            _persist(record)
            logger.info("Workflow %s started", workflow_id)
            stream = get_workflow().stream(initial_state, stream_mode="updates")
            try:
                for chunk in stream:
                    for _node_name, node_output in chunk.items():
                        if isinstance(node_output, dict):
                            _apply_node_update(record, _node_name, node_output, _node_errors)
                    _persist(record)
                    if _cancel_requested():
                        _cancelled = True
                        logger.info("Workflow %s bị hủy — dừng sau %d node.", workflow_id, len(record.completed_steps))
                        break
                    if _WORKFLOW_MAX_SECONDS and (time.monotonic() - _start) > _WORKFLOW_MAX_SECONDS:
                        _timed_out = True
                        logger.warning(
                            "Workflow %s vượt ngân sách %ds — dừng sớm sau %d node.",
                            workflow_id, _WORKFLOW_MAX_SECONDS, len(record.completed_steps),
                        )
                        break
            except WorkflowCancelled:
                _cancelled = True
                logger.info("Workflow %s bị hủy giữa node — dừng ngay.", workflow_id)
            except WorkflowDeadlineExceeded:
                _timed_out = True
                logger.warning("Workflow %s vượt ngân sách %ds giữa node — dừng.", workflow_id, _WORKFLOW_MAX_SECONDS)
            except CircuitOpenError as exc:
                _circuit_error = str(exc)
                logger.error("Workflow %s: %s", workflow_id, exc)
            finally:
                _close = getattr(stream, "close", None)
                if callable(_close):
                    _close()
        if _node_errors:
            record.error = _summarize_errors(_node_errors)
        if _timed_out:
            record.error = (record.error + " | " if record.error else "") + \
                f"[Timeout: vượt {_WORKFLOW_MAX_SECONDS}s, dừng sớm]"
        if _circuit_error is not None:
            agent_metrics.inc_breaker_open()
            record.status = WorkflowStatus.failed
            record.error = f"{CIRCUIT_OPEN_ERROR}: {_circuit_error}"
        elif not _cancelled:
            record.status = WorkflowStatus.completed

        # ── Clarifier Regen Loop (regen.py) ─────────────────────────────────────────
        if (
            record.status == WorkflowStatus.completed
            and not _timed_out
            and not _cancelled
            and _CLARIFIER_REGEN_LOOPS > 0
        ):
            deps = regen.RegenDeps(
                run_single_step=lambda **kw: run_single_step(**kw),
                parse_regen_list=lambda text: _parse_clarifier_regen_list(text),
                extract_artifacts=lambda role, out, wid: _extract_artifacts(role, out, wid),
                persist=_persist,
                cancel_requested=_cancel_requested,
                mark_running=lambda: setattr(record, "status", WorkflowStatus.running),
                artifact_roles=_ARTIFACT_ROLES,
                loops=_CLARIFIER_REGEN_LOOPS,
                step_kwargs={
                    "user_input": sanitized_input,
                    "project": req.project,
                    "tech_stack": req.tech_stack,
                    "rag_enabled": req.rag_enabled,
                    "rag_top_k": req.rag_top_k,
                    "ollama_base_url": OLLAMA_BASE_URL,
                    "rag_api_url": RAG_API_URL,
                },
            )
            try:
                with use_run(ctx):
                    regen.run_regen_loop(record, _node_errors, deps)
            except WorkflowCancelled:
                logger.info("Workflow %s bị hủy trong Clarifier regen loop.", workflow_id)
            except WorkflowDeadlineExceeded:
                record.error = (record.error + " | " if record.error else "") + \
                    f"[Timeout: vượt {_WORKFLOW_MAX_SECONDS}s trong regen, dừng sớm]"
            except CircuitOpenError as exc:
                agent_metrics.inc_breaker_open()
                _circuit_error = str(exc)
            record.current_step = None
            # W6: lỗi từng node không làm workflow 'failed' — giữ 'completed' sau regen.
            if _circuit_error is not None:
                record.status = WorkflowStatus.failed
                record.error = f"{CIRCUIT_OPEN_ERROR}: {_circuit_error}"
            else:
                record.status = WorkflowStatus.completed

    except Exception as exc:
        logger.exception("Workflow %s thất bại", workflow_id)
        record.status = WorkflowStatus.failed
        record.error = str(exc)
    finally:
        unregister_run(workflow_id)
        record.current_step = None
        if queue.decide(workflow_id):
            _mark_cancelled(record)
        else:
            if record.status not in _TERMINAL_STATUSES:
                _exc = sys.exc_info()[1]
                record.status = WorkflowStatus.failed
                record.error = ABORTED_ERROR + (f" ({type(_exc).__name__})" if _exc is not None else "")
            record.completed_at = datetime.now(timezone.utc).isoformat()
        _persist_final(record)
        agent_metrics.inc_workflow_finished(record.status.value)
        _duration = time.monotonic() - _start
        logger.info("Workflow %s hoàn thành với status=%s", workflow_id, record.status)
        _log_workflow_run(
            workflow_id=workflow_id,
            project=req.project,
            user_input=sanitized_input,
            completed_steps=record.completed_steps,
            status=record.status.value,
            error=record.error,
            duration_seconds=_duration,
        )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness rẻ (không I/O) — Docker healthcheck. Không cần token."""
    return {
        "status": "ok",
        "ollama_base_url": OLLAMA_BASE_URL,
        "rag_api_url": RAG_API_URL,
        "agents": len(AGENTS),
        "workflow_steps": WORKFLOW_STEPS,
    }


# Timeout (giây) của từng kiểm tra trong /health/ready.
_READY_TIMEOUT_SECONDS = 3.0


@app.get("/health/ready")
def health_ready() -> Response:
    """Readiness: Ollama /api/tags trả lời + SQLite đọc được (timeout ngắn). 503 nếu chưa sẵn sàng."""
    import requests  # local import — giống _validate_models_on_startup

    checks: dict[str, Any] = {}
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=_READY_TIMEOUT_SECONDS)
        resp.raise_for_status()
        checks["ollama"] = {"ok": True}
    except Exception as exc:
        checks["ollama"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        _get_store().ping()
        checks["sqlite"] = {"ok": True}
    except Exception as exc:
        checks["sqlite"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    ready = all(c["ok"] for c in checks.values())
    body = {"status": "ready" if ready else "not_ready", "checks": checks}
    return Response(
        content=json.dumps(body, ensure_ascii=False), status_code=200 if ready else 503,
        media_type="application/json",
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus text format (M14): workflow theo status, thời lượng bước, LLM, hàng đợi."""
    waiting, active = (0, 0)
    queue = _run_queue
    if queue is not None and not queue.closed:
        waiting, active = queue.depth()
    try:
        by_status = _get_store().count_by_status()
    except Exception as exc:
        logger.warning("/metrics: không đọc được store: %s", exc)
        by_status = {}
    agent_metrics.set_scrape_gauges(waiting, active, by_status)
    return Response(content=agent_metrics.render(), media_type=agent_metrics.CONTENT_TYPE_LATEST)


@app.get("/agents")
def list_agents() -> dict[str, Any]:
    """Liệt kê cấu hình tất cả agent: step_id, name, model và chuỗi phụ thuộc."""
    return {
        role: {
            "step_id": cfg.step_id,
            "name": cfg.name,
            "model": cfg.model,
            "depends_on": cfg.depends_on,
        }
        for role, cfg in AGENTS.items()
    }


# Chu kỳ (giây) endpoint /agent kiểm tra kết quả và client còn kết nối không.
_AGENT_POLL_SECONDS = 0.05


@app.post("/agent/{role}", response_model=AgentStepResponse)
async def run_agent_step(role: str, req: AgentStepRequest, request: Request) -> AgentStepResponse:
    """
    Chạy một bước agent đơn lẻ (H6: qua CÙNG hàng đợi / slot Ollama với workflow).

    - Hàng đợi đầy → 429. Hết ngân sách WORKFLOW_MAX_SECONDS → 504. Circuit breaker mở → 503.
      Lỗi bước → 500 (detail = lỗi).
    - Client ngắt kết nối khi job đang chờ → bỏ khỏi hàng đợi; khi đang chạy → đặt cờ hủy
      (vòng sinh file / retry dừng ở điểm kiểm tra kế tiếp) — không để việc mồ côi chạy mãi.
    """
    if role not in AGENTS:
        raise HTTPException(
            status_code=404,
            detail=f"Role '{role}' không tồn tại. Hợp lệ: {list(AGENTS.keys())}",
        )
    agent = AGENTS[role]
    logger.info("Bước đơn lẻ: role=%s project=%s", role, req.project)
    job_id = f"agent-{role}-{uuid.uuid4().hex[:12]}"
    ctx = RunContext.with_budget(job_id, float(_WORKFLOW_MAX_SECONDS))
    kwargs: dict[str, Any] = {
        "role": role,
        "user_input": _sanitize_input(req.user_input),
        "project": req.project,
        "extra_context": req.extra_context,
        "prev_outputs": req.prev_outputs,
        "tech_stack": req.tech_stack,
        "rag_enabled": req.rag_enabled,
        "rag_top_k": req.rag_top_k,
        "ollama_base_url": OLLAMA_BASE_URL,
        "rag_api_url": RAG_API_URL,
        "return_result": True,
    }
    job = _SingleStepJob(lambda: run_single_step(**kwargs), ctx)
    queue = _get_run_queue()
    try:
        queue.submit(job_id, job)
    except QueueFullError as full:
        raise HTTPException(status_code=429, detail=str(full), headers={"Retry-After": "30"}) from full

    polls = 0
    while not job.future.done():
        await asyncio.sleep(_AGENT_POLL_SECONDS)
        polls += 1
        if polls % 10 == 0 and await request.is_disconnected():
            ctx.cancel_event.set()
            queue.remove_waiting(job_id)
            logger.info("Bước đơn lẻ %s: client ngắt kết nối — hủy job.", job_id)
            raise HTTPException(status_code=499, detail="Client đã ngắt kết nối")
    if job.future.cancelled():
        raise HTTPException(status_code=503, detail="Job bị hủy (hàng đợi đóng)")
    exc = job.future.exception()
    if isinstance(exc, WorkflowDeadlineExceeded):
        raise HTTPException(status_code=504, detail=str(exc))
    if isinstance(exc, CircuitOpenError):
        raise HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, WorkflowInterrupted):
        raise HTTPException(status_code=499, detail=str(exc))
    if exc is not None:
        logger.error("Bước agent thất bại: role=%s: %s", role, exc)
        raise HTTPException(status_code=500, detail=str(exc))
    result = regen.coerce_result(role, job.future.result())
    if not result.ok and result.extra.get("exception"):
        raise HTTPException(status_code=500, detail=result.error or "step failed")
    return AgentStepResponse(
        role=role,
        name=agent.name,
        model=agent.model,
        output=result.output,
        ok=result.ok,
        error=result.error,
        metrics=result.metrics,
    )


@app.post("/workflow/run")
def start_workflow(req: WorkflowRunRequest) -> dict[str, Any]:
    """
    Gửi workflow SDLC 15 agent để chạy bất đồng bộ (429 khi hàng đợi đầy — M12).

    Trả về ngay với workflow_id và queue_position (vị trí hàng đợi, null nếu chạy ngay).
    Poll GET /workflow/{id}/status (nhẹ, ETag) hoặc GET /workflow/{id}; hủy bằng
    POST /workflow/{id}/cancel.
    """
    workflow_id = str(uuid.uuid4())
    sanitized_input = _sanitize_input(req.user_input)
    record = WorkflowRecord(
        workflow_id=workflow_id,
        status=WorkflowStatus.pending,
        project=req.project,
        user_input=sanitized_input,
        tech_stack=req.tech_stack,
        created_at=datetime.now(timezone.utc).isoformat(),
        rag_enabled=req.rag_enabled,
        rag_top_k=req.rag_top_k,
    )
    queue = _get_run_queue()
    # Ghi record pending + xếp hàng NGUYÊN TỬ (cùng lock hàng đợi). Hàng đợi đầy → kiểm tra
    # TRƯỚC khi ghi record (không để lại record pending mồ côi).
    with queue.lock:
        if queue.max_waiting and queue._queued_locked() >= queue.max_waiting:
            raise HTTPException(
                status_code=429,
                detail=f"Hàng đợi workflow đầy ({queue.max_waiting} run đang chờ) — thử lại sau.",
                headers={"Retry-After": "60"},
            )
        _store_workflow(record)
        queue_position = queue.submit(workflow_id, req)  # cùng lock → không thể đầy giữa chừng
    logger.info("Workflow %s đã được xếp hàng (queue_position=%s)", workflow_id, queue_position)
    return {
        "workflow_id": workflow_id,
        "status": "pending",
        "queue_position": queue_position,
        "message": f"Workflow đã được xếp hàng. Poll GET /workflow/{workflow_id}/status để kiểm tra trạng thái.",
    }


def _with_live_queue_state(record: WorkflowRecord) -> WorkflowRecord:
    """Gắn queue_position / cancel_requested hiện tại từ hàng đợi cho run chưa kết thúc."""
    if record.status in _TERMINAL_STATUSES:
        return record
    queue_position, cancel_requested = _get_run_queue().live_state(record.workflow_id)
    record.queue_position = queue_position if record.status == WorkflowStatus.pending else None
    record.cancel_requested = record.cancel_requested or cancel_requested
    return record


def _get_record_or_404(workflow_id: str) -> WorkflowRecord:
    _require_valid_id(workflow_id)
    record = _load_workflow(workflow_id)
    if record is None:
        # W2: không có trong SQLite (run cũ / đã bị retention xóa) → dựng lại từ disk (UUID).
        record = _reconstruct_from_disk(workflow_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Workflow '{workflow_id}' không tìm thấy. Có thể đã bị xóa khỏi store hoặc chưa bắt đầu.",
        )
    return _with_live_queue_state(record)


@app.get("/workflow/{workflow_id}", response_model=WorkflowRecord)
def get_workflow_status(workflow_id: str) -> WorkflowRecord:
    """Toàn bộ WorkflowRecord (kể cả step_outputs) của một run."""
    return _get_record_or_404(workflow_id)


def _step_status(record: WorkflowRecord, role: str) -> str:
    if role in record.failed_steps:
        return "failed"
    if role in record.stale_steps:
        return "stale"
    if role in record.completed_steps:
        return "completed"
    if record.current_step == role and record.status == WorkflowStatus.running:
        return "running"
    if record.status in _TERMINAL_STATUSES:
        return "skipped"
    return "pending"


def _status_payload(record: WorkflowRecord) -> dict[str, Any]:
    """Payload của GET /workflow/{id}/status — record KHÔNG có step_outputs (L5)."""
    total = len(WORKFLOW_STEPS)
    done = sum(1 for r in WORKFLOW_STEPS if r in record.completed_steps)
    steps = [
        {
            "role": role,
            "name": AGENTS[role].name,
            "status": _step_status(record, role),
            "error": record.step_errors.get(role),
            "metrics": record.step_metrics.get(role),
            "output_chars": len(record.step_outputs.get(role, "")),
            "static_check_count": len(record.static_checks.get(role, [])),
        }
        for role in WORKFLOW_STEPS
    ]
    return {
        "workflow_id": record.workflow_id,
        "status": record.status.value,
        "project": record.project,
        "tech_stack": record.tech_stack,
        "created_at": record.created_at,
        "completed_at": record.completed_at,
        "error": record.error,
        "queue_position": record.queue_position,
        "cancel_requested": record.cancel_requested,
        "current_step": record.current_step,
        "completed_steps": record.completed_steps,
        "failed_steps": record.failed_steps,
        "stale_steps": record.stale_steps,
        "progress": {"completed": done, "total": total, "percent": round(100 * done / total) if total else 0},
        "steps": steps,
        "artifacts": record.artifacts,
        "revision": record.revision,
        "resume_attempts": record.resume_attempts,
    }


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    if if_none_match.strip() == "*":
        return True
    bare = etag.strip('"')
    for candidate in if_none_match.split(","):
        c = candidate.strip()
        if c.startswith("W/"):
            c = c[2:]
        if c.strip('"') == bare:
            return True
    return False


@app.get("/workflow/{workflow_id}/status")
def get_workflow_light_status(workflow_id: str, request: Request) -> Response:
    """L5 — trạng thái NHẸ cho UI poll: record không kèm step_outputs + ETag (304 khi không đổi)."""
    payload = _status_payload(_get_record_or_404(workflow_id))
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    etag = '"' + hashlib.sha256(body.encode("utf-8")).hexdigest()[:32] + '"'
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


@app.post("/workflow/{workflow_id}/cancel")
def cancel_workflow(workflow_id: str) -> dict[str, str]:
    """
    C1 — hủy một workflow chưa kết thúc.

    - pending: hủy NGAY (bỏ khỏi hàng đợi) → {"status": "cancelled"}.
    - running: đặt cancel_requested + cancel_event (M9: vòng sinh file / retry dừng ở điểm
      kiểm tra kế tiếp) → {"status": "running"}.
    - 404: không tồn tại. 409: đã kết thúc hoặc đang chốt trạng thái cuối.
    """
    _require_valid_id(workflow_id)
    queue = _get_run_queue()
    with queue.lock:
        state = queue.state(workflow_id)
        if state == "running":
            queue.request_cancel(workflow_id)
            logger.info("Workflow %s: nhận yêu cầu hủy — dừng ở điểm kiểm tra kế tiếp.", workflow_id)
            return {"workflow_id": workflow_id, "status": WorkflowStatus.running.value}
        if state == "finishing":
            raise HTTPException(
                status_code=409,
                detail=f"Workflow '{workflow_id}' vừa kết thúc — không thể hủy.",
            )

        record = _load_workflow(workflow_id)
        if record is None:
            if state == "waiting":
                queue.remove_waiting(workflow_id)
                return {"workflow_id": workflow_id, "status": WorkflowStatus.cancelled.value}
            if _reconstruct_from_disk(workflow_id) is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Workflow '{workflow_id}' đã kết thúc — không thể hủy.",
                )
            raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' không tìm thấy.")
        if record.status in _TERMINAL_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=f"Workflow '{workflow_id}' đã kết thúc (status={record.status.value}) — không thể hủy.",
            )

        _mark_cancelled(record)
        _store_workflow(record)  # lỗi DB → 500 và hàng đợi giữ nguyên (chưa bỏ run)
        queue.remove_waiting(workflow_id)
    agent_metrics.inc_workflow_finished(WorkflowStatus.cancelled.value)
    logger.info("Workflow %s đã bị hủy khi chưa chạy (state=%s).", workflow_id, state)
    _log_workflow_run(
        workflow_id=workflow_id,
        project=record.project,
        user_input=record.user_input,
        completed_steps=record.completed_steps,
        status=record.status.value,
        error=record.error,
        duration_seconds=0.0,
    )
    return {"workflow_id": workflow_id, "status": WorkflowStatus.cancelled.value}


@app.get("/workflows")
def list_workflows(
    limit: int = Query(_LIST_DEFAULT_LIMIT, ge=1, le=MAX_STORED_WORKFLOWS),
) -> dict[str, Any]:
    """Liệt kê các workflow gần đây (mới nhất trước; mặc định 50, tối đa MAX_STORED_WORKFLOWS)."""
    rows = _get_store().list_recent(limit)
    return {
        "count": len(rows),
        "workflows": [
            {
                "workflow_id": r["workflow_id"],
                "status": r["status"],
                "project": r["project"],
                "completed_steps": r["completed_steps"],
                "total_steps": len(WORKFLOW_STEPS),
                "created_at": r["created_at"],
                "completed_at": r["completed_at"],
            }
            for r in rows
        ],
    }



@app.get("/workflow/{workflow_id}/artifacts")
def get_workflow_artifacts(workflow_id: str) -> dict[str, Any]:
    """Liệt kê artifacts đã lưu cho workflow (metadata only, không bao gồm nội dung file)."""
    _require_valid_id(workflow_id)
    record = _load_workflow(workflow_id)
    # Merge artifacts của record (SQLite) với disk (record đã bị retention xóa vẫn đọc được).
    disk_arts = _list_artifacts(workflow_id)
    if record is None and not disk_arts:
        raise HTTPException(
            status_code=404,
            detail=f"Workflow '{workflow_id}' không tìm thấy.",
        )
    # W2: nếu record không còn trong store nhưng artifact còn trên disk, vẫn trả về được.
    merged = {**disk_arts, **(record.artifacts if record else {})}
    return {"workflow_id": workflow_id, "artifacts": merged}


@app.get("/workflow/{workflow_id}/artifacts/{role}/{path:path}")
def get_artifact_file(
    workflow_id: str,
    role: str,
    path: str,
    download: bool = False,
) -> Any:
    """
    Trả về nội dung file artifact.
    GET ?download=1  → tải về dưới dạng binary.
    GET              → trả về JSON {path, language, content}.
    """
    _require_valid_id(workflow_id)
    # Validate role to prevent path traversal — only known artifact roles are valid.
    if role not in _ARTIFACT_ROLES:
        raise HTTPException(status_code=404, detail="File không tìm thấy.")

    result = _read_artifact(workflow_id, role, path)
    if result is None:
        raise HTTPException(status_code=404, detail="File không tìm thấy.")
    content, language = result
    if download:
        # Strip path separators and quote chars to prevent header injection.
        safe_filename = Path(path).name.replace('"', "").replace("\n", "").replace("\r", "")
        return Response(
            content=content.encode("utf-8"),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{safe_filename}"'},
        )
    return {"path": path, "language": language, "content": content}


@app.get("/ui", include_in_schema=False)
@app.get("/ui/", include_in_schema=False)
def workflow_ui() -> FileResponse:
    """Phục vụ SDLC Workflow UI (single-page application)."""
    return FileResponse(_STATIC_DIR / "workflow.html")
