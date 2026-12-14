"""
rag_sparse.py — Vector thưa (lexical) cho hybrid retrieval của rag-api (M2)
=========================================================================

Mục tiêu: bổ sung tín hiệu "khớp từ khóa" (tên hàm, mã lỗi, tên bảng, định danh như
`tenant_id`, `UserService.findById`, version `1.2.3`...) mà dense embedding hay bỏ lỡ.
Qdrant lưu vector thưa trong collection (named sparse vector "sparse") với
`Modifier.IDF` — IDF được Qdrant tính phía server trên toàn collection, nên phía client
chỉ cần gửi TF (đã bão hòa kiểu BM25) cho tài liệu và trọng số 1.0 cho câu hỏi.

Yêu cầu: chạy OFFLINE và TẤT ĐỊNH (không tải model, không phụ thuộc PYTHONHASHSEED):
  - Token hóa: chuẩn hóa Unicode NFC, casefold, regex `\\w` (Unicode-aware → giữ nguyên
    chữ tiếng Việt có dấu). Mỗi "từ" còn sinh thêm các mảnh con:
      * tên có dấu chấm  `os.path.join`  → os.path.join, os, path, join
      * snake_case       `tenant_id`     → tenant_id, tenant, id
      * camelCase        `findById`      → findbyid, find, by, id  (HTTPServer → http, server)
      * bỏ dấu tiếng Việt `người dùng`    → thêm biến thể "nguoi", "dung" để câu hỏi gõ
        không dấu vẫn khớp (câu có dấu khớp cả hai dạng → điểm cao hơn).
  - Term id = 4 byte đầu của blake2b(term) → số nguyên không dấu 32-bit (đúng kiểu chỉ
    số sparse của Qdrant). Va chạm hash hiếm và chỉ làm cộng dồn trọng số.
  - Giá trị: tài liệu dùng TF bão hòa BM25 (k1=1.2, không chuẩn hóa độ dài vì không có
    avgdl phía client); câu hỏi dùng 1.0 cho mỗi term (khuyến nghị của Qdrant khi dùng IDF).

Văn bản tài liệu đưa vào đây PHẢI giống văn bản được embed dense (đã gắn breadcrumb
"file › H1 › H2") để hai tín hiệu nói về cùng một nội dung.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

# Từ (Unicode) có thể nối bằng dấu chấm: os.path.join, v1.2.3, UserService.findById.
_WORD_RE = re.compile(r"\w+(?:\.\w+)*")
# Ranh giới camelCase: "findById" → find|By|Id ; "HTTPServer" → HTTP|Server ; "v2Api" → v2|Api.
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

_MIN_TERM_LEN = 2
_MAX_TERM_LEN = 64
# BM25 k1 — bão hòa tần suất: tf=1 → 1.0, tf=2 → 1.375, tf=10 → ~1.96 (thay vì 10).
_BM25_K1 = 1.2


def _strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt (và các dấu kết hợp khác); 'đ' → 'd'."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _keep(term: str) -> bool:
    return _MIN_TERM_LEN <= len(term) <= _MAX_TERM_LEN or (term.isdigit() and len(term) <= _MAX_TERM_LEN)


def _pieces(word: str) -> list[str]:
    """Các term (đã casefold) sinh ra từ một "từ" gốc (còn giữ hoa/thường để tách camelCase)."""
    out: list[str] = [word.casefold()]
    parts = word.split(".") if "." in word else [word]
    if len(parts) > 1:
        out.extend(p.casefold() for p in parts if p)
    for part in parts:
        sub = [s for s in part.split("_") if s]
        if len(sub) > 1:
            out.extend(s.casefold() for s in sub)
        for s in sub:
            camel = _CAMEL_RE.findall(s)
            if len(camel) > 1:
                out.extend(c.casefold() for c in camel)
    return out


def tokenize(text: str) -> list[str]:
    """Danh sách term (có lặp — giữ tần suất) của *text*. Tất định, không cần mạng."""
    if not text:
        return []
    text = unicodedata.normalize("NFC", text)
    terms: list[str] = []
    for match in _WORD_RE.finditer(text):
        for term in _pieces(match.group(0)):
            if not _keep(term):
                continue
            terms.append(term)
            folded = _strip_diacritics(term)
            if folded != term and _keep(folded):
                terms.append(folded)
    return terms


def term_id(term: str) -> int:
    """Id 32-bit không dấu, ổn định giữa các tiến trình/máy (không dùng hash() của Python)."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "little")


def _to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(weights)
    return indices, [float(weights[i]) for i in indices]


def document_sparse(text: str) -> tuple[list[int], list[float]]:
    """(indices, values) cho một chunk tài liệu: TF bão hòa BM25, IDF do Qdrant tính."""
    weights: dict[int, float] = {}
    for term, tf in Counter(tokenize(text)).items():
        tid = term_id(term)
        weights[tid] = weights.get(tid, 0.0) + tf * (_BM25_K1 + 1.0) / (tf + _BM25_K1)
    return _to_sparse(weights)


def query_sparse(text: str) -> tuple[list[int], list[float]]:
    """(indices, values) cho câu hỏi: mỗi term duy nhất trọng số 1.0."""
    weights: dict[int, float] = {}
    for term in set(tokenize(text)):
        tid = term_id(term)
        weights[tid] = weights.get(tid, 0.0) + 1.0
    return _to_sparse(weights)
