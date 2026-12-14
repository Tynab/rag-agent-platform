"""
rag_metrics.py — Prometheus metrics của rag-api (M14)
====================================================

Tách module riêng (tên có tiền tố `rag_` để không trùng module của agent-api trên
sys.path khi chạy test) để metric chỉ được đăng ký MỘT lần vào registry mặc định của
prometheus_client, kể cả khi app.py bị nạp lại dưới tên khác (test nạp "rag_api_app").

Expose qua GET /metrics của app.py (yêu cầu Bearer token như mọi route khác ngoài
GET /health). Nhãn chỉ gồm giá trị có tập nhỏ (route template, method, status, op,
project) — KHÔNG dùng path thô (vd. /ingest/jobs/<id>) để tránh bùng nổ cardinality.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200)

REQUEST_LATENCY = Histogram(
    "rag_http_request_duration_seconds",
    "Thời gian xử lý request HTTP của rag-api theo endpoint (route template).",
    ["endpoint", "method", "status"],
    buckets=_LATENCY_BUCKETS,
)
RETRIEVE_HITS = Histogram(
    "rag_retrieve_hits",
    "Số chunk (không tính graph) trả về sau truy hồi, theo op (Ask/Retrieve).",
    ["op"],
    buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20),
)
EMBED_LATENCY = Histogram(
    "rag_embed_duration_seconds",
    "Thời gian gọi Ollama /api/embed (kind=query: câu hỏi; kind=ingest: một batch ingest).",
    ["kind"],
    buckets=_LATENCY_BUCKETS,
)
RERANK_LATENCY = Histogram(
    "rag_rerank_duration_seconds",
    "Thời gian gọi reranker (RERANKER_URL).",
    buckets=_LATENCY_BUCKETS,
)
RERANK_FAILURES = Counter(
    "rag_rerank_failures_total",
    "Số lần gọi reranker lỗi (đã fallback về thứ tự fused).",
)
INGEST_CHUNKS = Counter(
    "rag_ingest_chunks_total",
    "Số chunk xử lý khi ingest theo kết quả (upserted / skipped_unchanged / stale_removed).",
    ["project", "result"],
)
INGEST_BATCHES = Counter(
    "rag_ingest_batches_total",
    "Số batch embed+upsert lúc ingest theo trạng thái (ok / failed).",
    ["status"],
)
INGEST_FAILURES = Counter(
    "rag_ingest_failures_total",
    "Số lần ingest một project lỗi hẳn (exception) hoặc reset bị hủy (giữ index cũ).",
    ["project", "kind"],
)


def render() -> tuple[bytes, str]:
    """(body, content-type) cho GET /metrics."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
