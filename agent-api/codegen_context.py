"""
codegen_context.py — Context theo ngân sách TOKEN cho coding role (P3/H3, M8)
============================================================================

Mô tả
-----
1. ``build_file_context``  — khối context RIÊNG cho từng file khi sinh code (mọi coding role:
   fe, mobile, dba, be, tech_lead, devsecops). Trước đây prompt sinh file chỉ có
   filename/description/language/tech stack → model bịa endpoint/field. Khối gồm:
     - đề bài rút gọn;
     - TL task mà file này cover;
     - đoạn SA (API contract / kiến trúc) và DBA (entity / schema) LIÊN QUAN tới file,
       chọn bằng điểm trùng từ khóa/định danh giữa filename+description và từng đơn vị
       (dòng bảng kèm header bảng, đoạn văn) — giữ heading section gốc;
     - đoạn liên quan từ output upstream khác (Designer cho FE, TA/Tester cho DevSecOps...);
     - top chunk RAG cho file này (truy vấn ngắn: ý định role + filename + description).
   Ngân sách chung FILEGEN_CONTEXT_TOKENS (mặc định 3000) chia theo trọng số; phần nào dùng
   không hết được nhường cho phần sau.
2. ``condense_dep_output`` — rút gọn output agent phụ thuộc theo ngân sách token (M8): giữ
   khối "## Output Summary" + (Clarifier) section lỗi sinh file / checklist / static checks
   + ĐẦU và ĐUÔI phần còn lại — không còn kiểu "chỉ giữ đầu" làm mất checklist ở cuối.
3. ``compact_context_tokens`` — _compact_context (giữ đề bài + tech stack + đuôi) theo token.

Mọi phép đếm token dùng token_budget.estimate_tokens (một bộ ước lượng dùng chung).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import prompts
from agents import AGENTS, AgentConfig
from resilience import unavailable_marker
from task_tracking import SUMMARY_HEADER, files_covering, task_keywords
from token_budget import estimate_tokens, head_tail, tokens_to_chars, truncate_to_tokens


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


# Ngân sách token của khối context từng file (P3).
FILEGEN_CONTEXT_TOKENS: int = _env_int("FILEGEN_CONTEXT_TOKENS", 3000)
# Số chunk RAG mỗi file (truy vấn riêng cho file).
FILEGEN_RAG_TOP_K: int = _env_int("FILEGEN_RAG_TOP_K", 2)
# Ngân sách token context gửi planner (thay cho user_input[:500] + 2.000 ký tự cũ).
PLANNER_CONTEXT_TOKENS: int = _env_int("PLANNER_CONTEXT_TOKENS", 3500)

# Trọng số chia ngân sách khối context từng file (thứ tự = thứ tự ưu tiên).
_FILE_CTX_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("goal", 0.10),
    ("tasks", 0.12),
    ("sa", 0.24),
    ("dba", 0.18),
    ("upstream", 0.14),
    ("rag", 0.22),
)
# Dep đã có phần riêng (không lặp trong "upstream").
_DEDICATED_DEPS = frozenset({"sa", "dba", "tl", "ba"})

_STOPWORDS = frozenset("""
src app apps lib libs index main test tests spec specs util utils helper helpers type types
the and for with from into this that file files code module modules component components
service services controller controllers page pages screen screens view views model models
config configs setup base core common shared impl implementation implement create add update
using use new all api tsx jsx mjs cjs json yaml yml md readme docs doc dto dtos interface
interfaces class function handler handlers route routes router entity entities schema schemas
""".split())


def _identifier_terms(text: str) -> set[str]:
    """Tách filename/description thành từ khóa: path, camelCase, snake/kebab; bỏ từ chung chung."""
    parts = re.split(r"[^A-Za-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text))
    terms: set[str] = set()
    for p in parts:
        w = p.lower()
        if len(w) < 3 or w in _STOPWORDS or w.isdigit():
            continue
        terms.add(w)
        if len(w) > 4 and w.endswith("s"):
            terms.add(w[:-1])  # users → user
    return terms


# ── Chọn đoạn liên quan theo điểm trùng từ khóa ─────────────────────────────────

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S|^\s{0,3}\*\*[^*]+\*\*\s*:?\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}")


@dataclass
class _Unit:
    order: int
    heading: str
    table_header: str
    text: str
    score: float = 0.0


def _units(text: str, label: str) -> list[_Unit]:
    """Tách Markdown thành đơn vị chấm điểm: dòng bảng (kèm header bảng) hoặc đoạn văn."""
    units: list[_Unit] = []
    heading = label
    table_header = ""
    para: list[str] = []
    lines = text.splitlines()

    def flush() -> None:
        if para:
            units.append(_Unit(len(units), heading, "", "\n".join(para)[:1200]))
            para.clear()

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            flush()
            table_header = ""
            continue
        if _HEADING_RE.match(line) and "|" not in line:
            flush()
            heading = f"{label} › {stripped.lstrip('#* ').rstrip('*: ')}"[:160]
            table_header = ""
            continue
        if "|" in stripped and stripped.count("|") >= 2:
            flush()
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if _TABLE_SEP_RE.match(nxt) and not table_header:
                table_header = stripped + "\n" + nxt.strip()
                continue
            if _TABLE_SEP_RE.match(stripped):
                continue
            units.append(_Unit(len(units), heading, table_header, stripped[:600]))
            continue
        para.append(line)
    flush()
    return units


def select_relevant(sources: list[tuple[str, str]], terms: set[str], max_tokens: int) -> str:
    """Chọn đơn vị có điểm cao nhất từ *sources* [(nhãn, text)] vừa *max_tokens*.

    Điểm = số từ khóa khác nhau xuất hiện (+1 cho mỗi định danh trùng nguyên từ). Đơn vị
    điểm 0 bị bỏ. Kết quả gom lại theo thứ tự gốc, mỗi heading / header bảng in một lần.
    """
    if max_tokens <= 0 or not terms:
        return ""
    all_units: list[_Unit] = []
    for label, text in sources:
        if text:
            all_units.extend(_units(text, label))
    for idx, u in enumerate(all_units):
        u.order = idx
        low = u.text.lower()
        words = set(re.findall(r"[a-z0-9]+", low))
        u.score = sum(1 for t in terms if t in low) + 0.5 * len(terms & words)
    ranked = sorted((u for u in all_units if u.score > 0), key=lambda u: (-u.score, u.order))
    chosen: list[_Unit] = []
    used = 0
    for u in ranked:
        cost = estimate_tokens(u.text) + 2
        extra = 0
        if not any(c.heading == u.heading for c in chosen):
            extra += estimate_tokens(u.heading) + 2
        if u.table_header and not any(c.table_header == u.table_header for c in chosen):
            extra += estimate_tokens(u.table_header) + 1
        if used + cost + extra > max_tokens:
            continue
        chosen.append(u)
        used += cost + extra
    chosen.sort(key=lambda u: u.order)
    out: list[str] = []
    last_heading, last_table = None, None
    for u in chosen:
        if u.heading != last_heading:
            out.append(f"**{u.heading}**")
            last_heading, last_table = u.heading, None
        if u.table_header and u.table_header != last_table:
            out.append(u.table_header)
            last_table = u.table_header
        elif not u.table_header:
            last_table = None
        out.append(u.text)
    return "\n".join(out)


# ── Rút gọn output agent phụ thuộc (M8) ─────────────────────────────────────────

_SECTION_START_RE = re.compile(r"^#{1,3}\s", re.MULTILINE)
# Section ở cuối output coding role mà Clarifier PHẢI thấy (lỗi sinh file, checklist, static check).
_CLARIFIER_SECTIONS = ("File generation errors", "Task Completion Checklist", "Static checks")


def _extract_section(text: str, title: str) -> tuple[str, str]:
    """Tách section Markdown có tiêu đề chứa *title* (tới heading cấp 1–3 tiếp theo).

    Trả (section, phần còn lại); không có → ("", text).
    """
    m = re.search(rf"^#{{1,3}}[^\n]*{re.escape(title)}[^\n]*$", text, re.MULTILINE)
    if not m:
        return "", text
    nxt = _SECTION_START_RE.search(text, m.end())
    end = nxt.start() if nxt else len(text)
    return text[m.start():end].rstrip(), (text[: m.start()] + text[end:])


def is_failed_output(text: str) -> bool:
    """Output đã lưu của một bước lỗi (hợp đồng hiển thị: bắt đầu "[LỖI trong <role>]")."""
    return text.startswith("[LỖI")


def condense_dep_output(text: str, max_tokens: int, *, include_review_sections: bool = False) -> str:
    """Rút gọn output một agent phụ thuộc về <= *max_tokens* token (xem docstring module)."""
    if estimate_tokens(text) <= max_tokens:
        return text
    pinned: list[str] = []
    rest = text
    summary, rest = _extract_section(rest, SUMMARY_HEADER.lstrip("# "))
    if summary:
        pinned.append(truncate_to_tokens(summary, max(32, max_tokens // 3)))
    if include_review_sections:
        share = max(32, max_tokens // 5)
        for title in _CLARIFIER_SECTIONS:
            sec, rest = _extract_section(rest, title)
            if sec:
                pinned.append(head_tail(sec, share, head_ratio=0.5))
    pinned_text = "\n\n".join(pinned)
    remaining = max_tokens - estimate_tokens(pinned_text) - 4
    body = head_tail(rest.strip(), remaining) if remaining > 16 else ""
    return (pinned_text + ("\n\n" + body if body else "")).strip()


def dep_tokens_from_chars(max_chars: int) -> int:
    """Ngân sách token tương ứng với giới hạn ký tự per-dep cũ (AgentConfig.per_dep_chars)."""
    return max(64, int(max_chars / 3.5))


# ── Context đã rút gọn theo token ───────────────────────────────────────────────

def compact_context_tokens(context: str, max_tokens: int, compact: Callable[[str, int], str]) -> str:
    """Áp *compact* (workflow._compact_context — theo ký tự) sao cho kết quả <= *max_tokens*."""
    chars = tokens_to_chars(max_tokens)
    out = compact(context, chars)
    while out and estimate_tokens(out) > max_tokens and chars > 64:
        chars = int(chars * 0.85)
        out = compact(context, chars)
    return out


# ── Khối context từng file (P3) ──────────────────────────────────────────────────

@dataclass
class CodegenInputs:
    """Dữ liệu node truyền cho _generate_artifacts_multi_turn để dựng context từng file."""

    step_outputs: dict[str, str] = field(default_factory=dict)
    failed_roles: frozenset[str] = frozenset()
    rag_enabled: bool = False
    rag_api_url: str = ""
    project: str | None = None


def _usable(role: str, inputs: CodegenInputs) -> str | None:
    text = inputs.step_outputs.get(role)
    if not text:
        return None
    if role in inputs.failed_roles or is_failed_output(text):
        return unavailable_marker(role)
    return text


def tasks_for_file(file_info: dict, tl_tasks: list[dict], limit: int = 6) -> list[dict]:
    """TL task file này cover: khớp kế hoạch (files_covering) trước, rồi task có từ khóa chung."""
    covered = [t for t in tl_tasks if files_covering(t, [file_info])]
    if covered:
        return covered[:limit]
    terms = _identifier_terms(f"{file_info.get('filename', '')} {file_info.get('description', '')}")
    scored = []
    for t in tl_tasks:
        hits = sum(1 for kw in task_keywords(t) if kw in terms)
        if hits:
            scored.append((hits, t))
    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored[:3]]


def build_file_context(
    role: str,
    agent: AgentConfig,
    file_info: dict,
    *,
    user_input: str,
    tl_tasks: list[dict],
    inputs: CodegenInputs | None,
    budget_tokens: int | None = None,
    rag_fn: Callable[[str, str, str | None, int], str] | None = None,
    rag_intent: str = "",
    review_compact: Callable[[int], str] | None = None,
) -> str:
    """Khối "## File context" cho một file — xem docstring module. Rỗng nếu không có gì.

    *review_compact*: review role (tech_lead, devsecops) cần bức tranh TỔNG của các agent
    trước thay vì đoạn khớp từ khóa → phần "upstream" = review_compact(ngân_sách_token)
    (workflow truyền _compact_context theo token: đề bài + tech stack + đuôi context).
    """
    inputs = inputs or CodegenInputs()
    budget = FILEGEN_CONTEXT_TOKENS if budget_tokens is None else budget_tokens
    if budget <= 0:
        return ""
    filename = str(file_info.get("filename") or "")
    description = str(file_info.get("description") or "")
    file_tasks = tasks_for_file(file_info, tl_tasks)
    terms = _identifier_terms(f"{filename} {description}")
    for t in file_tasks:
        terms |= set(task_keywords(t))

    def _goal(limit: int) -> str:
        return truncate_to_tokens(" ".join(user_input.split()), limit)

    def _tasks(limit: int) -> str:
        lines = [f"- {t.get('id', '')} {t.get('task', '')} [{t.get('priority', '—')}]".strip() for t in file_tasks]
        return truncate_to_tokens("\n".join(lines), limit)

    def _dep(dep: str, limit: int) -> str:
        text = _usable(dep, inputs)
        if text is None:
            return ""
        if text.startswith("[UNAVAILABLE"):
            return text
        return select_relevant([(AGENTS[dep].name.split(" — ")[0], text)], terms, limit)

    def _upstream(limit: int) -> str:
        if review_compact is not None:
            return review_compact(limit)
        sources: list[tuple[str, str]] = []
        markers: list[str] = []
        for dep in agent.depends_on:
            if dep in _DEDICATED_DEPS:
                continue
            text = _usable(dep, inputs)
            if text is None:
                continue
            if text.startswith("[UNAVAILABLE"):
                markers.append(text)
            else:
                sources.append((AGENTS[dep].name.split(" — ")[0], text))
        picked = select_relevant(sources, terms, limit - sum(estimate_tokens(m) for m in markers))
        return "\n".join([*markers, picked]).strip()

    def _rag(limit: int) -> str:
        if not (inputs.rag_enabled and inputs.rag_api_url and rag_fn is not None):
            return ""
        query = f"{rag_intent or agent.name}: {filename} — {description}"[:400]
        text = rag_fn(inputs.rag_api_url, query, inputs.project, FILEGEN_RAG_TOP_K)
        return truncate_to_tokens(text, limit) if text else ""

    builders: dict[str, tuple[str, Callable[[int], str]]] = {
        "goal": (prompts.FILE_CTX_GOAL, _goal),
        "tasks": (prompts.FILE_CTX_TASKS, _tasks),
        "sa": (prompts.FILE_CTX_SA, lambda n: _dep("sa", n) if role != "sa" else ""),
        "dba": (prompts.FILE_CTX_DBA, lambda n: _dep("dba", n) if role != "dba" else ""),
        "upstream": (prompts.FILE_CTX_UPSTREAM, _upstream),
        "rag": (prompts.FILE_CTX_RAG, _rag),
    }
    remaining = budget
    weights_left = sum(w for _, w in _FILE_CTX_WEIGHTS)
    parts: list[str] = []
    for key, weight in _FILE_CTX_WEIGHTS:
        alloc = int(remaining * weight / weights_left) if weights_left > 0 else 0
        weights_left -= weight
        title, fn = builders[key]
        body = fn(max(0, alloc - estimate_tokens(title) - 2)).strip() if alloc > 16 else ""
        if not body:
            continue
        block = f"{title}\n{body}"
        parts.append(block)
        remaining -= estimate_tokens(block) + 1
    if not parts:
        return ""
    return prompts.FILE_CTX_HDR + "\n" + "\n\n".join(parts) + "\n"
