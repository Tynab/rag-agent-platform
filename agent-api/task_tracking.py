"""
task_tracking.py — Đối chiếu TL task board với file sinh ra + khối tóm tắt output (M8, M14)
==========================================================================================

Một nguồn DUY NHẤT cho logic "task có được cover không" (trước đây lặp lại ở
_find_uncovered_tasks và _build_task_checklist của workflow.py).

Hai mức bằng chứng
------------------
- KẾ HOẠCH (``files_covering``): ít nhất max(1, n//2) từ khóa (>= 4 ký tự) của task xuất
  hiện trong filename + description của file planner đề xuất. Dùng để quyết định follow-up
  pass (giống hành vi cũ).
- NỘI DUNG (``content_evidence``): ít nhất max(1, ⌈n/3⌉) từ khóa của task xuất hiện trong
  NỘI DUNG file đã sinh THÀNH CÔNG. Checklist chỉ đánh "✅ Done" khi có cả hai — tên file /
  mô tả của planner không còn đủ để coi là xong (M14).

Trạng thái checklist
--------------------
    ✅ Done     file khớp task đã sinh thành công VÀ nội dung có bằng chứng từ khóa.
    ⏳ Partial  file khớp task đã sinh nhưng nội dung thiếu bằng chứng (hoặc chỉ có ở output
                single-call fallback).
    ❌ Missing  không file nào sinh thành công khớp task (file lỗi / planner bỏ sót).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Tiêu đề khối tóm tắt đầu output coding role (M8) — context của agent phụ thuộc giữ khối
# này trước tiên (codegen_context.condense_dep_output).
SUMMARY_HEADER = "## Output Summary"
CHECKLIST_TITLE = "## ✅ Task Completion Checklist (TL Task Board → Implementation)"

STATUS_DONE = "✅ Done"
STATUS_PARTIAL = "⏳ Partial"
STATUS_MISSING = "❌ Missing"

_TODO_RE = re.compile(r"\bTODO\b")


def task_keywords(task: dict) -> list[str]:
    """Từ khóa của một TL task: các từ (\\w) dài >= 4 ký tự, viết thường, theo thứ tự."""
    return [w for w in re.split(r"\W+", str(task.get("task", "")).lower()) if len(w) >= 4]


def _hits(keywords: list[str], text: str) -> int:
    low = text.lower()
    return sum(1 for kw in keywords if kw in low)


def _plan_text(file_info: dict) -> str:
    return f"{file_info.get('filename', '')} {file_info.get('description', '')}"


def files_covering(task: dict, file_infos: list[dict]) -> list[dict]:
    """File (theo kế hoạch: filename + description) cover *task* — xem docstring module."""
    kws = task_keywords(task)
    if not kws:
        return []
    threshold = max(1, len(kws) // 2)
    return [f for f in file_infos if _hits(kws, _plan_text(f)) >= threshold]


def find_uncovered_tasks(tl_tasks: list[dict], file_infos: list[dict]) -> list[dict]:
    """TL task chưa có file nào (trong *file_infos*) cover theo kế hoạch — cho follow-up pass.

    Task không có từ khóa nào đủ dài bị bỏ qua (không thể đối chiếu).
    """
    return [t for t in tl_tasks if task_keywords(t) and not files_covering(t, file_infos)]


def content_evidence(task: dict, contents: list[str]) -> bool:
    """True nếu nội dung *contents* chứa đủ từ khóa của *task* — xem docstring module."""
    kws = task_keywords(task)
    if not kws:
        return False
    threshold = max(1, math.ceil(len(kws) / 3))
    return _hits(kws, "\n".join(contents)) >= threshold


@dataclass
class ChecklistResult:
    """Bảng checklist Markdown + thống kê cho khối tóm tắt."""

    markdown: str = ""
    rows: list[dict] = field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r["status"] == status)

    def not_done(self) -> list[dict]:
        return [r for r in self.rows if r["status"] != STATUS_DONE]


def build_task_checklist(
    tl_tasks: list[dict],
    file_infos: list[dict],
    contents: dict[str, str] | None = None,
    *,
    fallback_text: str | None = None,
) -> ChecklistResult:
    """Bảng Task Completion Checklist đối chiếu mọi TL task với file sinh THÀNH CÔNG.

    *file_infos*: file đã sinh thành công (dict planner: filename/description/language).
    *contents*: filename → nội dung đã sinh (bằng chứng). *fallback_text*: output của nhánh
    single-call (không có file riêng) — task có bằng chứng trong đó được tính ⏳ Partial.
    """
    result = ChecklistResult()
    if not tl_tasks:
        return result
    contents = contents or {}
    lines: list[str] = [
        "\n---",
        CHECKLIST_TITLE,
        "",
        "| # | Task | Priority | Status | File(s) / Section |",
        "|---|------|----------|--------|-------------------|",
    ]
    for task in tl_tasks:
        task_text = str(task.get("task", ""))
        matched = files_covering(task, file_infos)
        names = [str(f.get("filename", "")) for f in matched]
        if matched and content_evidence(task, [contents.get(n, "") for n in names]):
            status = STATUS_DONE
        elif matched:
            status = STATUS_PARTIAL
        elif fallback_text and content_evidence(task, [fallback_text]):
            status = STATUS_PARTIAL
        else:
            status = STATUS_MISSING
        files_label = ", ".join(f"`{fn}`" for fn in names[:2]) if names else "—"
        task_display = (task_text[:60] + "…") if len(task_text) > 60 else task_text
        lines.append(
            f"| {task.get('id', '—')} | {task_display} | {task.get('priority', '—')} | {status} | {files_label} |"
        )
        result.rows.append({"id": task.get("id", "—"), "task": task_text, "status": status, "files": names})
    result.markdown = "\n".join(lines)
    return result


def _flat(text: str, max_chars: int = 120) -> str:
    """Một dòng an toàn cho Markdown: gộp khoảng trắng, bỏ backtick, vô hiệu "### FILE:"."""
    flat = " ".join(str(text).split()).replace("`", "'")
    flat = re.sub(r"#+\s*FILE:", "FILE:", flat, flags=re.IGNORECASE)
    return flat if len(flat) <= max_chars else flat[: max_chars - 1] + "…"


def build_output_summary(
    *,
    generated: list[str],
    failed: dict[str, str],
    checklist: ChecklistResult | None = None,
    static_findings: int = 0,
    todo_markers: int = 0,
    note: str = "",
) -> str:
    """Khối tóm tắt có cấu trúc ở ĐẦU output coding role (M8) — sinh bằng code, không gọi LLM.

    Agent phụ thuộc (Tech Lead, Tester, DevSecOps, Clarifier) chỉ thấy phần đầu + đuôi của
    output dài; khối này bảo đảm họ luôn thấy: file nào đã sinh, file nào lỗi, TL task nào
    chưa xong, số cảnh báo static check.
    """
    lines = [SUMMARY_HEADER]
    shown = ", ".join(f"`{_flat(n, 100)}`" for n in generated[:12])
    more = f" (+{len(generated) - 12} more)" if len(generated) > 12 else ""
    lines.append(f"- Files generated ({len(generated)}): {shown or 'none'}{more}")
    if failed:
        errs = "; ".join(f"`{_flat(n, 80)}` ({_flat(e, 80)})" for n, e in list(failed.items())[:8])
        lines.append(f"- File-generation errors ({len(failed)}): {errs}")
    else:
        lines.append("- File-generation errors: none")
    if checklist is not None and checklist.rows:
        lines.append(
            f"- TL tasks: {checklist.count(STATUS_DONE)} done, {checklist.count(STATUS_PARTIAL)} partial, "
            f"{checklist.count(STATUS_MISSING)} missing (of {len(checklist.rows)})"
        )
        pending = checklist.not_done()
        if pending:
            items = "; ".join(f"{_flat(r['id'], 20)} {_flat(r['task'], 70)} [{r['status']}]" for r in pending[:8])
            extra = f"; +{len(pending) - 8} more" if len(pending) > 8 else ""
            lines.append(f"- Open items (uncovered / partial TL tasks): {items}{extra}")
    if todo_markers:
        lines.append(f"- TODO markers left in generated code: {todo_markers}")
    if static_findings:
        lines.append(f"- Static check warnings: {static_findings} (see \"Static checks\" section)")
    if note:
        lines.append(f"- Note: {_flat(note, 200)}")
    return "\n".join(lines) + "\n"


def count_todo_markers(contents: list[str]) -> int:
    return sum(len(_TODO_RE.findall(c)) for c in contents)
