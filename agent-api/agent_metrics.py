"""
agent_metrics.py — Metric Prometheus của agent-api (GET /metrics)
=================================================================

Registry RIÊNG (không dùng REGISTRY toàn cục của prometheus_client) để module có thể được
import nhiều lần trong test mà không lỗi "Duplicated timeseries", và /metrics chỉ phơi
metric của agent-api (không kèm metric process/GC mặc định).

Metric
------
    agent_workflows{status}                        Gauge   — số workflow trong store theo status (tính lúc scrape)
    agent_workflows_finished_total{status}          Counter — workflow kết thúc theo status (từ lúc process chạy)
    agent_step_duration_seconds{role}               Histogram — thời gian chạy một bước (node / regen / /agent)
    agent_steps_total{role,outcome}                 Counter — bước kết thúc theo kết quả ok|failed
    agent_llm_call_duration_seconds{kind,model}     Histogram — độ trễ một lời gọi LLM (một lần thử)
    agent_llm_tokens_total{kind,model,type}         Counter — token prompt (prompt_eval_count) / completion (eval_count)
    agent_llm_errors_total{kind,model,infra}        Counter — lỗi lời gọi LLM (infra=true: lỗi hạ tầng)
    agent_llm_retries_total{kind,model}             Counter — số lần thử lại
    agent_circuit_breaker_open_total                Counter — số lần breaker mở (workflow bị dừng)
    agent_queue_depth                               Gauge   — số job đang chờ slot (tính lúc scrape)
    agent_active_runs                               Gauge   — số job đang giữ slot (tính lúc scrape)

prometheus_client là dependency bắt buộc (requirements.txt); nếu vắng (môi trường dev tối
giản) mọi hàm ghi metric là no-op và /metrics trả 503.
"""

from __future__ import annotations

from typing import Any

try:
    from prometheus_client import CONTENT_TYPE_LATEST as _CONTENT_TYPE
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

    AVAILABLE = True
except ImportError:  # pragma: no cover — dependency bắt buộc trong image
    AVAILABLE = False
    _CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

CONTENT_TYPE_LATEST: str = _CONTENT_TYPE

_STEP_BUCKETS = (1, 5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200)
_LLM_BUCKETS = (0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200)

REGISTRY: Any = None
_m: dict[str, Any] = {}

if AVAILABLE:
    REGISTRY = CollectorRegistry(auto_describe=True)
    _m["workflows"] = Gauge(
        "agent_workflows", "Workflows in the store by status", ["status"], registry=REGISTRY)
    _m["finished"] = Counter(
        "agent_workflows_finished_total", "Workflows finished by final status", ["status"], registry=REGISTRY)
    _m["step_duration"] = Histogram(
        "agent_step_duration_seconds", "Duration of one SDLC step", ["role"],
        buckets=_STEP_BUCKETS, registry=REGISTRY)
    _m["steps"] = Counter(
        "agent_steps_total", "Steps finished by outcome", ["role", "outcome"], registry=REGISTRY)
    _m["llm_latency"] = Histogram(
        "agent_llm_call_duration_seconds", "Latency of one LLM call attempt", ["kind", "model"],
        buckets=_LLM_BUCKETS, registry=REGISTRY)
    _m["llm_tokens"] = Counter(
        "agent_llm_tokens_total", "LLM tokens (prompt_eval_count / eval_count)", ["kind", "model", "type"],
        registry=REGISTRY)
    _m["llm_errors"] = Counter(
        "agent_llm_errors_total", "LLM call errors", ["kind", "model", "infra"], registry=REGISTRY)
    _m["llm_retries"] = Counter(
        "agent_llm_retries_total", "LLM call retries", ["kind", "model"], registry=REGISTRY)
    _m["breaker_open"] = Counter(
        "agent_circuit_breaker_open_total", "Circuit breaker openings (workflow aborted)", registry=REGISTRY)
    _m["queue_depth"] = Gauge("agent_queue_depth", "Jobs waiting for a run slot", registry=REGISTRY)
    _m["active_runs"] = Gauge("agent_active_runs", "Jobs holding a run slot", registry=REGISTRY)


def observe_step(role: str, duration_s: float, ok: bool) -> None:
    if AVAILABLE:
        _m["step_duration"].labels(role=role).observe(max(0.0, duration_s))
        _m["steps"].labels(role=role, outcome="ok" if ok else "failed").inc()


def observe_llm_call(kind: str, model: str, seconds: float) -> None:
    if AVAILABLE:
        _m["llm_latency"].labels(kind=kind, model=model).observe(max(0.0, seconds))


def add_llm_tokens(kind: str, model: str, prompt: int, completion: int) -> None:
    if AVAILABLE:
        if prompt:
            _m["llm_tokens"].labels(kind=kind, model=model, type="prompt").inc(prompt)
        if completion:
            _m["llm_tokens"].labels(kind=kind, model=model, type="completion").inc(completion)


def inc_llm_error(kind: str, model: str, infra: bool) -> None:
    if AVAILABLE:
        _m["llm_errors"].labels(kind=kind, model=model, infra="true" if infra else "false").inc()


def inc_llm_retry(kind: str, model: str) -> None:
    if AVAILABLE:
        _m["llm_retries"].labels(kind=kind, model=model).inc()


def inc_breaker_open() -> None:
    if AVAILABLE:
        _m["breaker_open"].inc()


def inc_workflow_finished(status: str) -> None:
    if AVAILABLE:
        _m["finished"].labels(status=status).inc()


def set_scrape_gauges(queue_depth: int, active_runs: int, by_status: dict[str, int]) -> None:
    """Cập nhật các gauge tính lúc scrape (hàng đợi + số workflow theo status)."""
    if not AVAILABLE:
        return
    _m["queue_depth"].set(queue_depth)
    _m["active_runs"].set(active_runs)
    for status in ("pending", "running", "completed", "failed", "cancelled"):
        _m["workflows"].labels(status=status).set(by_status.get(status, 0))


def render() -> bytes:
    """Văn bản exposition format của registry agent-api."""
    if not AVAILABLE:
        return b""
    return bytes(generate_latest(REGISTRY))
