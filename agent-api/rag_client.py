"""
rag_client.py — Gọi POST /retrieve của rag-api + dựng câu truy vấn RAG theo role (M13)
=====================================================================================

Câu truy vấn
------------
Trước đây mỗi role gửi ``rag_query_hint + ": " + user_input`` (tới 10.000 ký tự) — embed
một chuỗi dài như vậy làm loãng vector, kết quả gần như giống nhau cho mọi role. Giờ:

    q1 = <ý định ngắn của role> + ": " + <đề bài rút gọn ~120 token>
    q2 = <ý định ngắn của role> + ": " + <thực thể / endpoint chính từ output upstream>

Hai truy vấn được gửi riêng, kết quả GỘP + KHỬ TRÙNG LẶP theo nội dung chunk, xen kẽ
(q1[0], q2[0], q1[1]...) và cắt còn top_k chunk.

Xác thực / timeout
------------------
    RAG_API_TOKEN          có giá trị → gửi "Authorization: Bearer <token>" tới rag-api.
    RAG_RETRIEVE_TIMEOUT   timeout (giây) của MỖI lời gọi /retrieve (mặc định 30). /retrieve
                           chỉ embed + search nên không cần timeout dài; biến cũ RAG_TIMEOUT
                           (600, từ thời gọi /ask) chỉ còn được đọc làm fallback khi biến mới
                           không được đặt.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter

import requests
from agents import AgentConfig
from token_budget import truncate_to_tokens

logger = logging.getLogger("agent-rag")


def _retrieve_timeout_from_env() -> float:
    raw = os.environ.get("RAG_RETRIEVE_TIMEOUT", "").strip()
    if raw:
        return float(raw)
    legacy = os.environ.get("RAG_TIMEOUT", "").strip()
    return float(legacy) if legacy else 30.0


RAG_RETRIEVE_TIMEOUT: float = _retrieve_timeout_from_env()
RAG_API_TOKEN: str = os.environ.get("RAG_API_TOKEN", "").strip()

# Số token tối đa của phần đề bài trong câu truy vấn RAG.
_QUERY_REQUEST_TOKENS = 120
# Số cụm đầu của rag_query_hint dùng làm "ý định" của role.
_INTENT_PHRASES = 4
_SOURCE_LABEL_RE = re.compile(r"^\s*\[(?:SOURCE|GRAPH CONTEXT)\s*\d+\][^\n]*\n?", re.IGNORECASE)
_BLOCK_SEP = "\n\n---\n\n"
_API_PATH_RE = re.compile(r"(?:\b(?:GET|POST|PUT|PATCH|DELETE)\s+)?(/api/[A-Za-z0-9_\-/{}:.]+)")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b")


def role_intent(agent: AgentConfig) -> str:
    """Ý định ngắn của role: vài cụm đầu của rag_query_hint (hoặc tên agent)."""
    hint = agent.rag_query_hint or agent.name
    phrases = [p.strip() for p in hint.split(",") if p.strip()]
    return ", ".join(phrases[:_INTENT_PHRASES]) or agent.name


def condensed_request(user_input: str, max_tokens: int = _QUERY_REQUEST_TOKENS) -> str:
    """Đề bài gộp khoảng trắng, cắt còn *max_tokens* token."""
    return truncate_to_tokens(" ".join(user_input.split()), max_tokens)


def key_entities(step_outputs: dict[str, str], roles: tuple[str, ...] = ("sa", "dba", "ba"), limit: int = 8) -> list[str]:
    """Endpoint (/api/...) và tên thực thể CamelCase xuất hiện nhiều nhất trong output upstream."""
    counter: Counter[str] = Counter()
    for role in roles:
        text = step_outputs.get(role) or ""
        if not text or text.startswith("[LỖI"):
            continue
        counter.update(m.rstrip("/.:") for m in _API_PATH_RE.findall(text))
        counter.update(_ENTITY_RE.findall(text))
    return [k for k, _ in counter.most_common(limit)]


def build_queries(agent: AgentConfig, user_input: str, step_outputs: dict[str, str] | None = None) -> list[str]:
    """Danh sách truy vấn RAG (1–2 câu ngắn) cho *agent* — xem docstring module."""
    intent = role_intent(agent)
    queries = [f"{intent}: {condensed_request(user_input)}"]
    entities = key_entities(step_outputs or {})
    if entities:
        queries.append(f"{intent}: {', '.join(entities)}")
    return queries


def _headers() -> dict[str, str] | None:
    return {"Authorization": f"Bearer {RAG_API_TOKEN}"} if RAG_API_TOKEN else None


def query_rag(
    rag_api_url: str, question: str, project: str | None, top_k: int, *, timeout: float | None = None,
) -> str:
    """Gọi /retrieve của rag-api; trả context thô (chunk nguyên văn + nguồn) hoặc "" khi lỗi.

    F10: /retrieve chỉ embed + search (không gọi LLM). Lỗi RAG không bao giờ dừng workflow.
    """
    try:
        payload: dict = {"question": question, "top_k": top_k}
        if project:
            payload["project"] = project
        kwargs: dict = {"json": payload, "timeout": RAG_RETRIEVE_TIMEOUT if timeout is None else timeout}
        headers = _headers()
        if headers:
            kwargs["headers"] = headers
        resp = requests.post(f"{rag_api_url}/retrieve", **kwargs)
        resp.raise_for_status()
        return resp.json().get("context", "")
    except Exception as exc:
        logger.warning("RAG query failed (non-fatal): %s", exc)
        return ""


def _block_key(block: str) -> str:
    return " ".join(_SOURCE_LABEL_RE.sub("", block, count=1).split()).lower()


def merge_contexts(contexts: list[str], top_k: int) -> str:
    """Gộp nhiều context /retrieve: tách chunk theo "---", khử trùng lặp, xen kẽ, giữ *top_k*."""
    split = [[b for b in ctx.split(_BLOCK_SEP) if b.strip()] for ctx in contexts if ctx]
    seen: set[str] = set()
    merged: list[str] = []
    for i in range(max((len(s) for s in split), default=0)):
        for blocks in split:
            if i < len(blocks) and len(merged) < top_k:
                key = _block_key(blocks[i])
                if key and key not in seen:
                    seen.add(key)
                    merged.append(blocks[i])
    return _BLOCK_SEP.join(merged)


def retrieve_for_queries(
    rag_api_url: str, queries: list[str], project: str | None, top_k: int, *, query_fn=None,
) -> str:
    """Chạy từng truy vấn rồi merge_contexts; *query_fn* mặc định query_rag (test thay được)."""
    fn = query_fn or query_rag
    contexts = [fn(rag_api_url, q, project, top_k) for q in queries if q.strip()]
    if len(contexts) == 1:
        return contexts[0]
    return merge_contexts(contexts, top_k)
