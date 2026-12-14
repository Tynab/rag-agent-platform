"""
rag_rerank.py — Client reranker tùy chọn cho rag-api (M2)
========================================================

Bật khi RERANKER_URL khác rỗng. Reranker là một service cục bộ (offline) chạy cross-
encoder (vd. bge-reranker-v2-m3, Qwen3-Reranker) — rag-api KHÔNG tự tải model nào.

Hai giao thức (RERANKER_API):
  tei  — HuggingFace text-embeddings-inference:
         POST {RERANKER_URL}/rerank  {"query": q, "texts": [...]}
         → [{"index": i, "score": s}, ...]
  jina — API kiểu Jina/Cohere mà llama.cpp (llama-server --reranking), vLLM, Infinity
         đều hỗ trợ: POST {RERANKER_URL}  {"model", "query", "documents", "top_n"}
         → {"results": [{"index": i, "relevance_score": s}, ...]}
         RERANKER_URL là URL đầy đủ của endpoint, vd. http://reranker:8080/v1/rerank.

Lỗi (timeout, HTTP lỗi, phản hồi sai định dạng) → raise RerankError; app.py ghi
warning + metric rồi giữ nguyên thứ tự fused (không làm hỏng truy hồi).
"""

from __future__ import annotations

import os
from typing import Any

import httpx

RERANKER_URL: str = os.environ.get("RERANKER_URL", "").strip().rstrip("/")
RERANKER_MODEL: str = os.environ.get("RERANKER_MODEL", "").strip()
RERANKER_API: str = os.environ.get("RERANKER_API", "tei").strip().lower() or "tei"
RERANKER_TIMEOUT: float = float(os.environ.get("RERANKER_TIMEOUT", "15"))
# Cắt bớt mỗi văn bản gửi reranker (ký tự) — cross-encoder thường giới hạn 512–8192 token.
_MAX_DOC_CHARS = 4000


class RerankError(RuntimeError):
    """Reranker không trả được điểm hợp lệ."""


def enabled() -> bool:
    return bool(RERANKER_URL)


def _parse_scores(items: Any, score_key: str, n: int) -> list[float]:
    if not isinstance(items, list):
        raise RerankError(f"phản hồi reranker không phải danh sách: {type(items).__name__}")
    scores: list[float | None] = [None] * n
    for item in items:
        try:
            idx = int(item["index"])
            score = float(item[score_key])
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankError(f"phần tử reranker sai định dạng: {item!r}") from exc
        if not 0 <= idx < n:
            raise RerankError(f"index reranker ngoài phạm vi: {idx}")
        scores[idx] = score
    if any(s is None for s in scores):
        raise RerankError("reranker không trả điểm cho mọi tài liệu")
    return [float(s) for s in scores if s is not None]


def rerank(query: str, documents: list[str]) -> list[float]:
    """Điểm relevance cho từng tài liệu, cùng thứ tự với *documents*. Raise RerankError."""
    if not documents:
        return []
    docs = [d[:_MAX_DOC_CHARS] for d in documents]
    try:
        with httpx.Client(timeout=RERANKER_TIMEOUT) as client:
            if RERANKER_API == "jina":
                body: dict[str, Any] = {"query": query, "documents": docs, "top_n": len(docs)}
                if RERANKER_MODEL:
                    body["model"] = RERANKER_MODEL
                resp = client.post(RERANKER_URL, json=body)
                resp.raise_for_status()
                data = resp.json()
                results = data.get("results") if isinstance(data, dict) else None
                return _parse_scores(results, "relevance_score", len(docs))
            if RERANKER_API != "tei":
                raise RerankError(f"RERANKER_API không hỗ trợ: {RERANKER_API!r} (tei | jina)")
            resp = client.post(f"{RERANKER_URL}/rerank", json={"query": query, "texts": docs})
            resp.raise_for_status()
            return _parse_scores(resp.json(), "score", len(docs))
    except RerankError:
        raise
    except Exception as exc:  # httpx lỗi mạng/HTTP, JSON lỗi...
        raise RerankError(f"{type(exc).__name__}: {exc}") from exc
