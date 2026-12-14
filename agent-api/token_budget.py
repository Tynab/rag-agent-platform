"""
token_budget.py — Ước lượng số token và cắt text theo ngân sách TOKEN (không tải tokenizer)
==========================================================================================

Mọi ngân sách context của agent-api (context sinh từng file, context planner, context
agent phụ thuộc, trần num_predict theo cửa sổ num_ctx) dùng CHUNG một bộ ước lượng ở
đây để các phép tính nhất quán với nhau.

Bộ ước lượng
------------
Không tải tokenizer (runtime phải OFFLINE, và mỗi model Ollama có tokenizer riêng):

    tokens ≈ ascii_chars / 3.5 + non_ascii_chars / 1.5

- 3,5 ký tự/token: trung bình thực nghiệm của BPE (Llama/Qwen/Gemma) trên văn bản tiếng
  Anh + code + Markdown (tiếng Anh thuần ~4, code nhiều ký hiệu ~3).
- Ký tự ngoài ASCII (tiếng Việt có dấu, CJK, emoji) tách thành nhiều token hơn → tính
  1,5 ký tự/token. Ước lượng thiên về DƯ (an toàn cho num_ctx), không cần chính xác tuyệt đối.

Hàm xuất khẩu
-------------
    estimate_tokens(text)                    → int
    tokens_to_chars(tokens)                  → int (số ký tự Latin tương ứng — chỉ để cắt thô)
    truncate_to_tokens(text, max_tokens)     → str (giữ ĐẦU)
    truncate_tail_to_tokens(text, max_tokens)→ str (giữ ĐUÔI)
    head_tail(text, max_tokens, head_ratio)  → str (giữ đầu + đuôi, chèn OMISSION_MARKER)
"""

from __future__ import annotations

import math

# Ký tự Latin (ASCII) trung bình trên mỗi token — xem docstring module.
CHARS_PER_TOKEN_LATIN = 3.5
# Ký tự ngoài ASCII trên mỗi token (tiếng Việt có dấu, CJK...).
CHARS_PER_TOKEN_OTHER = 1.5

# Marker chèn giữa phần đầu và phần đuôi khi head_tail() phải bỏ đoạn giữa. Viết rõ là
# "đã lược bỏ" (tiếng Anh — output agent là tiếng Anh) để model không cố "điền" lại.
OMISSION_MARKER = "\n[… middle of this output omitted to fit the context budget …]\n"


def estimate_tokens(text: str) -> int:
    """Ước lượng số token của *text* (xem công thức ở docstring module)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return math.ceil(ascii_chars / CHARS_PER_TOKEN_LATIN + other / CHARS_PER_TOKEN_OTHER)


def tokens_to_chars(tokens: int) -> int:
    """Số ký tự Latin xấp xỉ ứng với *tokens* token (dùng để cắt thô trước khi tinh chỉnh)."""
    return max(0, int(tokens * CHARS_PER_TOKEN_LATIN))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Giữ phần ĐẦU của *text* sao cho estimate_tokens(kết quả) <= *max_tokens*.

    Cắt thô theo tokens_to_chars rồi thu nhỏ dần (text nhiều ký tự ngoài ASCII tốn token
    hơn). Không thêm marker — caller tự quyết định có ghi chú việc cắt hay không.
    """
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    cut = min(len(text), tokens_to_chars(max_tokens))
    out = text[:cut]
    while out and estimate_tokens(out) > max_tokens:
        cut = int(cut * 0.9)
        out = text[:cut]
    return out


def truncate_tail_to_tokens(text: str, max_tokens: int) -> str:
    """Như truncate_to_tokens nhưng giữ phần ĐUÔI của *text*."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    cut = min(len(text), tokens_to_chars(max_tokens))
    out = text[-cut:] if cut else ""
    while out and estimate_tokens(out) > max_tokens:
        cut = int(cut * 0.9)
        out = text[-cut:] if cut else ""
    return out


def head_tail(text: str, max_tokens: int, head_ratio: float = 0.65) -> str:
    """Rút gọn *text* về <= *max_tokens* token, giữ cả ĐẦU lẫn ĐUÔI.

    Cắt kiểu "chỉ giữ đầu" làm mất phần cuối output (checklist, kết luận, danh sách lỗi)
    — vốn là phần agent phía sau cần nhất. Đoạn giữa bị bỏ được thay bằng OMISSION_MARKER.
    """
    if estimate_tokens(text) <= max_tokens:
        return text
    marker_tokens = estimate_tokens(OMISSION_MARKER)
    usable = max_tokens - marker_tokens
    if usable <= 8:
        return truncate_to_tokens(text, max_tokens)
    head_budget = int(usable * head_ratio)
    head = truncate_to_tokens(text, head_budget)
    tail = truncate_tail_to_tokens(text[len(head):], usable - estimate_tokens(head))
    return head.rstrip() + OMISSION_MARKER + tail.lstrip()
