"""
parsers.py — Bộ parse output LLM của SDLC workflow (L10, L2)
============================================================

Tách khỏi workflow.py; workflow.py re-export mọi tên để import cũ vẫn chạy.

Nội dung
--------
- ``_strip_thinking``           bỏ <think>...</think> của reasoning model.
- TL task board                 ``_extract_tl_tasks(role, tl_output)``: JSON block
                                ``{"task_boards": {...}}`` TRƯỚC (L2), bảng Markdown làm fallback.
- Clarifier §10                 ``_parse_clarifier_regen_list(text)``: JSON block
                                ``{"regenerate": [...]}`` TRƯỚC (L2), regex bảng/văn xuôi làm fallback.
- JSON                          ``_extract_json_array``, ``extract_json_blocks``, ``parse_planner_files``.
- Code fence                    ``_strip_code_fence`` (bóc fence bọc ngoài nội dung file).
"""

from __future__ import annotations

import json as _json
import logging
import re
from typing import Any

from agents import AGENTS, WORKFLOW_STEPS
from artifacts import find_fenced_blocks

logger = logging.getLogger("agent-parsers")


# ── Reasoning model: bỏ chain-of-thought ───────────────────────────────────────

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    """Loại bỏ chain-of-thought <think>...</think> khỏi output của reasoning model.

    Một số model (qwen3, deepseek-r1, qwq...) phát ra chain-of-thought nội bộ
    trong tag <think>. Người dùng không cần thấy phần này — chỉ giữ lại
    phần nội dung thực sự sau khi quá trình suy luận kết thúc.

    Ngoài block đóng đủ cặp, xử lý hai dạng lệch:
    - "</think>" mồ côi (template đã chèn sẵn "<think>" vào prompt nên output chỉ có
      tag đóng) → bỏ mọi thứ tới hết tag đóng CUỐI CÙNG.
    - "<think>" không có tag đóng (chạm trần num_predict giữa lúc suy luận) → bỏ từ
      tag mở tới hết văn bản. Kết quả có thể rỗng — caller coi rỗng là thất bại /
      output quá ngắn, KHÔNG lưu bản nháp suy luận thành file hay báo cáo.
    """
    text = _THINK_BLOCK_RE.sub("", text)
    closes = list(_THINK_CLOSE_RE.finditer(text))
    if closes:
        text = text[closes[-1].end():]
    opened = _THINK_OPEN_RE.search(text)
    if opened:
        text = text[:opened.start()]
    return text.strip()



# ── TL task board (Markdown) ─────────────────────────────────────────────────────

# Ánh xạ từ role engineer sang các từ khóa tiêu đề section trong TL output
# (AgentConfig.tl_sections). Dùng để định vị bảng task board tương ứng khi parse.
_TL_ROLE_SECTIONS: dict[str, list[str]] = {
    role: list(cfg.tl_sections) for role, cfg in AGENTS.items() if cfg.tl_sections
}

# Nhận diện dòng heading section trong TL output:
#   - Markdown:        "## 5. Mobile Task Board", "### §6 BE Task Board", "## FE Task Board"
#   - Số/đậm, không #: "**5. Mobile Task Board**", "5. Mobile Task Board", "§5 Mobile ..."
#   - Cả dòng in đậm:  "**Mobile Task Board**"
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*)$")
_MD_HEADING_NUM_RE = re.compile(r"^(?:\*\*|__)?\s*(?:§\s*)?(\d{1,2})(?:[.)]|\s)")
_NUM_HEADING_RE = re.compile(r"^\s{0,3}(?:\*\*|__)?\s*(?:§\s*(\d{1,2})[.)]?|(\d{1,2})[.)])\s+\S")
_BOLD_HEADING_RE = re.compile(r"^\s{0,3}(?:\*\*[^*]+\*\*|__[^_]+__)\s*:?\s*$")
# Level giả cho heading không có '#' — luôn "thấp" hơn mọi heading Markdown.
_PLAIN_HEADING_LEVEL = 7

# Giá trị priority hợp lệ trong TL task board.
_TL_PRIORITIES: frozenset[str] = frozenset({"P0", "P1", "P2", "HIGH", "MED", "LOW", "H", "M", "L"})


def _heading_info(line: str) -> tuple[int, int | None] | None:
    """Phân loại một dòng có phải heading section hay không.

    Trả về (level, số section): level 1-6 cho heading Markdown '#',
    _PLAIN_HEADING_LEVEL cho heading dạng số/in đậm không có '#'.
    Số section là None nếu tiêu đề không đánh số. Trả về None với dòng bảng,
    văn bản thường, danh sách gạch đầu dòng...
    """
    # Dòng chứa '|' là dòng bảng — kể cả bảng GFM không có '|' đầu dòng ("# | Task | ...").
    if "|" in line:
        return None
    m = _MD_HEADING_RE.match(line)
    if m:
        num = _MD_HEADING_NUM_RE.match(m.group(2))
        return len(m.group(1)), (int(num.group(1)) if num else None)
    m = _NUM_HEADING_RE.match(line)
    if m:
        return _PLAIN_HEADING_LEVEL, int(m.group(1) or m.group(2))
    if _BOLD_HEADING_RE.match(line):
        return _PLAIN_HEADING_LEVEL, None
    return None


def _ends_section(start: tuple[int, int | None], cand: tuple[int, int | None]) -> bool:
    """True nếu heading *cand* kết thúc section bắt đầu bởi heading *start*.

    - Heading Markdown kết thúc section khi cùng cấp hoặc cao hơn (số '#' <= start).
      Heading con sâu hơn ("#### Sprint 1") vẫn thuộc section.
    - Heading không có '#' chỉ kết thúc section cũng không có '#'. Nếu section có
      đánh số thì chỉ dừng ở heading có số lớn hơn — tránh dừng ở danh sách đánh số
      "1. ..." hay nhãn in đậm "**Sprint 1**" bên trong section.
    """
    level, num = start
    c_level, c_num = cand
    if c_level < _PLAIN_HEADING_LEVEL:
        return c_level <= level
    if level < _PLAIN_HEADING_LEVEL:
        return False
    if num is not None:
        return c_num is not None and c_num > num
    return True


def _find_tl_section(role: str, text: str) -> str:
    """Trả về đoạn text của TL task board cho *role* (từ heading tới heading kế tiếp).

    Ưu tiên dòng HEADING chứa từ khóa của role — tránh bắt nhầm tham chiếu chéo
    nằm trong bảng khác (ví dụ "→ see §4 FE Task Board" trong §3 Dependency Map).
    Nếu model format lỏng (tiêu đề không phải heading) → fallback dòng đầu tiên
    không phải dòng bảng có chứa từ khóa. Trả về "" nếu không tìm thấy.
    """
    patterns = _TL_ROLE_SECTIONS.get(role)
    if not patterns:
        return ""
    lines = text.split("\n")
    start = next(
        (i for i, ln in enumerate(lines) if _heading_info(ln) and any(p in ln for p in patterns)),
        None,
    )
    if start is None:
        start = next(
            (i for i, ln in enumerate(lines)
             if not ln.lstrip().startswith("|") and any(p in ln for p in patterns)),
            None,
        )
    if start is None:
        return ""

    start_info = _heading_info(lines[start]) or (_PLAIN_HEADING_LEVEL, None)
    end = len(lines)
    for j in range(start + 1, len(lines)):
        cand = _heading_info(lines[j])
        if cand and _ends_section(start_info, cand):
            end = j
            break
    return "\n".join(lines[start:end])


def _split_md_row(line: str) -> list[str]:
    """Tách một dòng bảng Markdown thành các cell — GIỮ cell rỗng để cột không bị lệch."""
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def _is_md_separator(cells: list[str]) -> bool:
    """True nếu dòng là dòng kẻ phân cách bảng Markdown (|---|:--:|)."""
    non_empty = [c.replace(" ", "") for c in cells if c.strip()]
    return bool(non_empty) and all(re.fullmatch(r":?-+:?", c) for c in non_empty)


def _tl_table_columns(header: list[str]) -> tuple[int | None, int | None, int | None]:
    """Xác định (cột id, cột tên task, cột priority) từ dòng tiêu đề bảng TL."""
    names = [c.strip("*_ ").lower() for c in header]
    task_col = next(
        (names.index(n) for n in ("task", "task name", "task title", "title", "task description", "description")
         if n in names),
        None,
    )
    prio_col = next((k for k, n in enumerate(names) if n.startswith("priority")), None)
    id_col = (
        0 if names and task_col != 0 and names[0] in ("#", "id", "no", "no.", "stt", "task id", "task #")
        else None
    )
    return id_col, task_col, prio_col


def _extract_tl_tasks(role: str, context: str) -> list[dict]:
    """Phân tích bảng TL task board cho *role*.

    *context* nên là output THÔ của TL agent (step_outputs["tl"]) — context tổng hợp
    chỉ giữ 3.000 ký tự đầu của TL nên §5–§7 (Mobile/BE/DBA board) thường bị cắt mất.
    Vẫn nhận context tổng hợp để tương thích ngược.

    Section được cắt tại heading cùng cấp tiếp theo (xem _find_tl_section). Trong
    section, dòng tiêu đề bảng (dòng ngay trước dòng kẻ ---) được dùng để xác định
    cột Task / # / Priority thay vì đếm như một task.

    Trả về:
        list[dict]: Danh sách task, mỗi phần tử có {id, task, priority}.
        Trả về [] nếu không tìm thấy section hoặc bảng không thể parse.

    L2: block ```json {"task_boards": {...}} (TL được yêu cầu in ở cuối) được dùng TRƯỚC;
    thiếu / hỏng / rỗng cho role này → fallback parse bảng Markdown như cũ.
    """
    from_json = _tl_tasks_from_json(role, context)
    if from_json is not None:
        return from_json
    section_text = _find_tl_section(role, context)
    if not section_text:
        return []

    lines = section_text.split("\n")
    # (id_col, task_col, prio_col) của bảng hiện tại — None nếu bảng không có tiêu đề.
    columns: tuple[int | None, int | None, int | None] | None = None
    tasks: list[dict] = []
    for i, line in enumerate(lines):
        if "|" not in line:
            continue
        row = _split_md_row(line)
        if _is_md_separator(row):
            continue
        # Dòng ngay trước dòng kẻ --- là tiêu đề bảng: dùng để map cột, không phải task.
        if i + 1 < len(lines) and "|" in lines[i + 1] and _is_md_separator(_split_md_row(lines[i + 1])):
            columns = _tl_table_columns(row)
            continue

        id_col, task_col, prio_col = columns or (None, None, None)
        if task_col is not None:
            if task_col >= len(row):
                continue
            task_text = row[task_col]
            tid = row[id_col].lstrip("#").strip() if id_col is not None and row[id_col] else ""
            prio_vals = [row[prio_col]] if prio_col is not None and prio_col < len(row) else []
        else:
            # Bảng không có tiêu đề nhận diện được → heuristic cũ theo vị trí cột.
            cells = [c for c in row if c]
            if len(cells) < 2:
                continue
            first = cells[0]
            if first.lower() in ("#", "task", "id", "no") or first.startswith("-"):
                continue
            # Nếu cột đầu là số thứ tự thì tên task ở cột 2.
            task_idx = 1 if first.lstrip("#").strip().isdigit() else 0
            task_text = cells[task_idx]
            tid = first.lstrip("#").strip() if task_idx == 1 else ""
            # Quét các cột sau tên task để tìm P0/P1/P2/HIGH/MED/LOW.
            prio_vals = [cells[task_idx + k] for k in (3, 4, 5) if task_idx + k < len(cells)]

        task_text = task_text.strip()
        if not task_text or len(task_text) < 4 or task_text.lower() in ("task", "description"):
            continue
        priority = "—"
        for val in prio_vals:
            tokens = val.strip("*_ ").upper().split()
            if tokens and tokens[0] in _TL_PRIORITIES:
                priority = tokens[0]
                break
        tasks.append({"id": tid or str(len(tasks) + 1), "task": task_text, "priority": priority})
    return tasks


# ── Clarifier §10 (Markdown) ─────────────────────────────────────────────────────

# Tập hợp role được phép re-generate trong Clarifier Regen Loop (AgentConfig.regen_eligible).
# Loại trừ planning roles (ba, pm, sa, ta, designer, tl, tester) để tránh
# thay đổi foundation phân tích nghiệp vụ, và loại clarifier để ngăn vòng lặp vô tận.
_REGEN_ELIGIBLE_ROLES: frozenset[str] = frozenset(
    role for role, cfg in AGENTS.items() if cfg.regen_eligible
)


# Nhận diện tên role trong §10 của Clarifier. Mỗi named group = một role thuộc
# _REGEN_ELIGIBLE_ROLES; alias gồm role id, tên hiển thị và dạng viết đầy đủ.
# Dùng (?<!\w)…(?!\w) thay cho \b để "tech_lead" khớp nguyên cụm và "be" không
# khớp bên trong "devsecops"/"because".
_REGEN_ROLE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?P<tech_lead>tech[\s_-]?lead)"
    r"|(?P<devsecops>dev[\s-]?sec[\s-]?ops|devops)"
    r"|(?P<fe>front[\s-]?end|fe)"
    r"|(?P<be>back[\s-]?end|be)"
    r"|(?P<mobile>mobile)"
    r"|(?P<dba>dba)"
    r"|(?P<da>data[\s-]analy(?:st|sis)|da)"
    r")(?!\w)",
    re.IGNORECASE,
)
# Từ đệm hay đi kèm tên role trong cell ("BE Agent", "Backend Engineering", "FE và Mobile").
_REGEN_FILLER_RE = re.compile(r"(?<!\w)(?:agents?|roles?|engineer(?:ing)?|team|and|or|và)(?!\w)", re.IGNORECASE)
# Giữa hai tên role chỉ có dấu phân cách danh sách ("be and dba", "FE, BE", "FE/Mobile").
# Bắt buộc có dấu phẩy/gạch chéo/"and"… — chỉ khoảng trắng ("should be FE-owned") không tính.
_REGEN_LIST_SEP_RE = re.compile(r"\s*(?:[,/&+]\s*(?:(?:and|or|và)\s+)?|(?:and|or|và)\s+)", re.IGNORECASE)
# Câu phủ định việc re-gen ("No agent needs to be regenerated", "không cần re-gen").
_REGEN_NEGATION_RE = re.compile(
    r"(?<!\w)(?:no|none|nothing|not|never|không)(?!\w)(?:\W+\w+){0,5}?\W+"
    r"(?:re.?gen\w*|required|necessary|needed|cần)",
    re.IGNORECASE,
)
# Dòng heading §10: tiền tố markdown (#, **, __) + số "10" tuỳ chọn, xét ở ĐẦU DÒNG.
_SEC10_LINE_RE = re.compile(
    r"^\s*(?P<md>#{1,6}|\*\*|__)?\s*(?:§\s*)?(?P<num>10\s*[.):\-–—](?!\d))?\s*[*_]*\s*(?P<rest>.*)$"
)
_REGEN_TITLE_RE = re.compile(r"(?P<rec>Recommended\s+)?Re.?generation\b", re.IGNORECASE)
_TABLE_SEP_CELL_RE = re.compile(r":?-{2,}:?")


def _find_regen_section(clarifier_output: str) -> str | None:
    """Trích nội dung §10 Recommended Re-generation List (không gồm dòng heading).

    Chỉ nhận heading ở ĐẦU DÒNG — trích dẫn giữa câu như "BA §10 RTM" hay
    "→ see §10" ở các section trước bị bỏ qua. Thứ tự ưu tiên (lấy dòng cuối
    cùng của mỗi loại vì §10 là section cuối):
      1. heading (#/**/số 10) có tiêu đề "Re-generation";
      2. dòng trần bắt đầu bằng "Recommended Re-generation";
      3. heading markdown/bold đánh số "10." (model đổi/dịch tiêu đề).
    Section kết thúc ở heading markdown cùng cấp trở lên hoặc section đánh số ≥ 11.
    """
    lines = clarifier_output.splitlines()
    titled: int | None = None
    titled_bare: int | None = None
    numbered: int | None = None
    for i, line in enumerate(lines):
        m = _SEC10_LINE_RE.match(line)
        if not m:
            continue
        heading_like = m.group("md") or m.group("num")
        t = _REGEN_TITLE_RE.match(m.group("rest"))
        if t and heading_like:
            titled = i
        elif t and t.group("rec"):
            titled_bare = i
        elif m.group("md") and m.group("num"):
            numbered = i
    start = next((i for i in (titled, titled_bare, numbered) if i is not None), None)
    if start is None:
        return None

    # _SEC10_LINE_RE luôn khớp (mọi thành phần đều tuỳ chọn) — kiểm tra None chỉ để mypy hài lòng.
    start_m = _SEC10_LINE_RE.match(lines[start])
    md = (start_m.group("md") if start_m else None) or ""
    level = len(md) if md.startswith("#") else 6
    stop_re = re.compile(
        rf"^\s*(?:#{{1,{level}}}\s+\S|(?:#{{1,6}}\s*|\*\*|__)?\s*(?:§\s*)?(?:1[1-9]|[2-9]\d)\s*[.)]\s+[*_]*[A-Z])"
    )
    body: list[str] = []
    for line in lines[start + 1:]:
        if stop_re.match(line):
            break
        body.append(line)
    return "\n".join(body)


def _regen_roles_in(text: str, *, prose: bool = False, role_only: bool = False) -> set[str]:
    """Tìm role được phép re-gen nhắc tới trong một cell bảng hoặc một câu văn.

    - Cell chỉ gồm tên role (+ từ đệm "Agent"/"Engineer", dấu phân cách) như "be",
      "FE, Mobile, DBA", "BE (Backend)" → nhận TẤT CẢ role trong cell.
    - Ngược lại, match "yếu" chỉ được nhận khi có ngữ cảnh role: là từ đầu tiên
      của cell bảng ("be (critical)"), theo sau bởi "agent"/"role", nằm trong
      `backtick`, hoặc đứng cạnh một tên role khác qua dấu phân cách danh sách
      ("the be and dba agents"). Match yếu gồm "be"/"da" viết thường (trùng động
      từ "to be"...) và — trong văn xuôi — dạng mô tả "frontend"/"backend"/"data analyst".
    role_only=True: bỏ qua text không phải cell "chỉ gồm tên role" (dùng cho bảng
    không xác định được cột "Agent Role").
    """
    matches = list(_REGEN_ROLE_RE.finditer(text))
    if not matches:
        return set()
    rest = _REGEN_FILLER_RE.sub(" ", _REGEN_ROLE_RE.sub(" ", text))
    if not re.search(r"[^\W_]", rest):
        return {g for m in matches if (g := m.lastgroup)}
    if role_only:
        return set()

    def _weak(m: re.Match) -> bool:
        word = m.group(0)
        if word.lower() in {"be", "da"}:
            return not word.isupper()
        return prose and m.lastgroup in {"fe", "be", "da"} and len(word) > 3

    def _in_list(a: re.Match, b: re.Match) -> bool:
        return bool(_REGEN_LIST_SEP_RE.fullmatch(text[a.end():b.start()]))

    found: set[str] = set()
    for i, m in enumerate(matches):
        # Mỗi nhánh của _REGEN_ROLE_RE là một named group → lastgroup không bao giờ None.
        role = m.lastgroup
        if role is None:
            continue
        if _weak(m):
            before, after = text[:m.start()], text[m.end():]
            has_ctx = (
                (not prose and not re.search(r"[^\W_]", before))
                or re.match(r"\s*(?:agents?|roles?)(?!\w)", after, re.IGNORECASE)
                or (before.endswith("`") and after.startswith("`"))
                or (i > 0 and _in_list(matches[i - 1], m))
                or (i + 1 < len(matches) and _in_list(m, matches[i + 1]))
            )
            if not has_ctx:
                continue
        found.add(role)
    return found


def _parse_clarifier_regen_list(clarifier_output: str) -> list[str]:
    """Parse §10 Recommended Re-generation List từ Clarifier output.

    Tìm heading §10 thật (đầu dòng), đọc bảng và chỉ quét cột "Agent Role";
    mỗi cell có thể chứa nhiều role ("FE, Mobile"), tất cả đều được lấy.
    Chỉ trả về các role thuộc _REGEN_ELIGIBLE_ROLES (loại trừ planning roles
    và clarifier để ngăn infinite loop).
    Kết quả được sắp xếp theo thứ tự WORKFLOW_STEPS (tất định, không phụ thuộc hash seed).
    Trả về list rỗng nếu §10 không có trong output, bảng rỗng, hoặc không có gì để re-gen.

    L2: block ```json {"regenerate": [{"role", "reason"}]} được dùng TRƯỚC (kể cả danh
    sách rỗng = không cần regen); không có / hỏng → fallback regex bảng + văn xuôi bên dưới.
    """
    from_json = _regen_roles_from_json(clarifier_output)
    if from_json is not None:
        return from_json
    section_text = _find_regen_section(clarifier_output)
    if section_text is None:
        return []

    # Gom các dòng bảng liên tiếp thành từng bảng; mỗi dòng → list cell (giữ cell rỗng
    # để đúng chỉ số cột khi đối chiếu với header).
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in section_text.splitlines():
        s = line.strip()
        if s.startswith("|") or s.count("|") >= 2:
            if s.startswith("|"):
                s = s[1:]
            if s.endswith("|"):
                s = s[:-1]
            current.append([c.strip() for c in s.split("|")])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)

    seen: set[str] = set()
    for rows in tables:
        # Header = dòng ngay trước dòng kẻ phân cách (|---|---|); cột role = cell
        # header đầu tiên chứa "agent"/"role". Không có header → chỉ nhận cell
        # "chỉ gồm tên role" để không đọc nhầm cột Reason/Sections.
        sep_idx = next(
            (i for i, r in enumerate(rows) if all(_TABLE_SEP_CELL_RE.fullmatch(c) or not c for c in r)),
            None,
        )
        role_col: int | None = None
        data_rows = rows
        if sep_idx is not None:
            data_rows = rows[sep_idx + 1:]
            if sep_idx > 0:
                role_col = next(
                    (j for j, c in enumerate(rows[sep_idx - 1])
                     if re.search(r"agent|role|vai\s*trò", c, re.IGNORECASE)),
                    None,
                )
        for cells in data_rows:
            row_roles: set[str] = set()
            if role_col is not None and role_col < len(cells):
                row_roles = _regen_roles_in(cells[role_col])
            if not row_roles:
                # Dòng lệch cột hoặc bảng không header: chỉ nhận cell thuần tên role.
                for cell in cells:
                    row_roles |= _regen_roles_in(cell, role_only=True)
            seen |= row_roles

    # W4 — fallback prose/bullet: CHỈ khi §10 không có bảng nào (model liệt kê dạng
    # gạch đầu dòng/câu văn). Bảng rỗng = "không cần re-gen" theo prompt → không
    # fallback. Quét từng câu, bỏ câu phủ định ("No agent needs to be regenerated").
    # Không tách theo ";" để "No re-generation needed; FE, BE are fine" bị bỏ trọn câu.
    if not tables:
        for sentence in re.split(r"(?<=[.!?])\s+|\n", section_text):
            if sentence.strip() and not _REGEN_NEGATION_RE.search(sentence):
                seen |= _regen_roles_in(sentence, prose=True)

    # Trả về theo thứ tự WORKFLOW_STEPS để đảm bảo dependency được tôn trọng:
    # agent phụ thuộc vào agent khác sẽ được re-gen sau agent đó.
    return [r for r in WORKFLOW_STEPS if r in seen]


# ── Code fence / JSON array ─────────────────────────────────────────────────────

# Info string của fence được coi là "tài liệu markdown" (lớp bọc hợp lệ của file .md).
_MD_FENCE_LANGS: frozenset[str] = frozenset({"markdown", "md", "mdx"})


def _strip_code_fence(content: str, language: str, filename: str = "") -> str:
    """Bóc code fence BAO NGOÀI (```lang ... ```) mà model bọc quanh nội dung file.

    Chỉ bóc khi fence thực sự là lớp bọc (F3). Dùng find_fenced_blocks() — quét
    fence-aware theo CommonMark, chịu được fence lồng nhau — thay cho regex lazy cũ
    vốn lấy block ĐẦU TIÊN ở bất kỳ đâu và cắt ở ``` đóng đầu tiên:
    - File markdown (language markdown/md hoặc *filename* đuôi .md): fence bên trong
      là NỘI DUNG file → chỉ bóc khi output là MỘT block ```markdown/```md (có thể kèm
      lời dẫn/lời kết) hoặc một block ``` trơn phủ toàn bộ output; ngược lại giữ nguyên.
    - File code: một block duy nhất (kèm hoặc không kèm lời dẫn) → bóc; nhiều block
      (file + ví dụ sử dụng) → ưu tiên block đúng ngôn ngữ, rồi tới block đầu tiên.
    """
    text   = content.strip()
    blocks = find_fenced_blocks(text)
    if not blocks:
        return text
    first = blocks[0]
    lang  = language.strip().lower()
    if lang in _MD_FENCE_LANGS or filename.lower().endswith((".md", ".mdx", ".markdown")):
        whole = len(blocks) == 1 and first.start == 0 and first.end == len(text)
        if len(blocks) == 1 and (first.lang in _MD_FENCE_LANGS or (whole and not first.info)):
            return first.body.lstrip("\r\n").rstrip()
        return text
    chosen = first
    if len(blocks) > 1:
        chosen = next((b for b in blocks if b.lang == lang), first)
    return chosen.body.lstrip("\r\n").rstrip()


_JSON_DECODER = _json.JSONDecoder()


def _extract_json_array(text: str) -> list | None:
    """Trích JSON array (danh sách object) đầu tiên hợp lệ trong output của planner.

    Thử json raw_decode tại từng vị trí '[' — thay cho regex non-greedy \\[.*?\\]
    vốn dừng ở ']' đầu tiên, kể cả ']' nằm trong chuỗi ("app/users/[id]/page.tsx"),
    trong nhãn prose ("[Assumption] ...") hoặc trong mảng lồng của một field.
    Bỏ qua mảng không chứa object nào (ví dụ mảng chuỗi lồng bên trong).
    Trả về None nếu không tìm thấy.
    """
    idx = text.find("[")
    while idx != -1:
        try:
            obj, _end = _JSON_DECODER.raw_decode(text, idx)
        except ValueError:
            obj = None
        if isinstance(obj, list) and any(isinstance(item, dict) for item in obj):
            return obj
        idx = text.find("[", idx + 1)
    return None


# ── JSON block có rào (```json ... ```) — L2 ─────────────────────────────────────

_JSON_FENCE_LANGS: frozenset[str] = frozenset({"json", "jsonc", "json5"})


def extract_json_blocks(text: str) -> list[Any]:
    """Parse mọi code block ```json cấp ngoài cùng trong *text* (block lỗi cú pháp bị bỏ qua).

    Trả về theo thứ tự xuất hiện. Dùng find_fenced_blocks (fence-aware, CommonMark).
    """
    found: list[Any] = []
    for block in find_fenced_blocks(text or ""):
        if block.lang not in _JSON_FENCE_LANGS:
            continue
        try:
            found.append(_json.loads(block.body))
        except ValueError:
            continue
    return found


def _last_json_with_key(text: str, key: str) -> dict | None:
    """Object JSON CUỐI CÙNG (trong các block ```json) có khóa *key*; None nếu không có."""
    for obj in reversed(extract_json_blocks(text)):
        if isinstance(obj, dict) and key in obj:
            return obj
    return None


def parse_planner_files(content: str) -> list[dict] | None:
    """Danh sách file từ output planner: object ``{"files": [...]}`` (structured output L1)
    hoặc JSON array trần (định dạng cũ). None nếu không parse được gì.
    """
    text = content.strip()
    try:
        obj = _json.loads(text)
    except ValueError:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("files"), list):
        return [f for f in obj["files"] if isinstance(f, dict)]
    if isinstance(obj, list) and any(isinstance(f, dict) for f in obj):
        return [f for f in obj if isinstance(f, dict)]
    arr = _extract_json_array(text)
    if arr is None:
        return None
    return [f for f in arr if isinstance(f, dict)]


# ── TL task board dạng JSON (L2) ────────────────────────────────────────────────

def _tl_tasks_from_json(role: str, text: str) -> list[dict] | None:
    """Task của *role* từ block ```json {"task_boards": {role: [...]}}; None → dùng fallback regex.

    Trả list rỗng KHÔNG được coi là "có dữ liệu" (TL có thể in block mẫu rỗng) → None.
    """
    obj = _last_json_with_key(text, "task_boards")
    if obj is None:
        return None
    boards = obj.get("task_boards")
    if not isinstance(boards, dict):
        return None
    items = boards.get(role)
    if not isinstance(items, list):
        return None
    tasks: list[dict] = []
    for item in items:
        if isinstance(item, str):
            item = {"task": item}
        if not isinstance(item, dict):
            continue
        task_text = " ".join(str(item.get("task") or item.get("title") or "").split())
        if len(task_text) < 4:
            continue
        priority = str(item.get("priority") or "—").strip().upper().split(" ")[0] or "—"
        if priority not in _TL_PRIORITIES:
            priority = "—"
        tid = str(item.get("id") or "").lstrip("#").strip()
        tasks.append({"id": tid or str(len(tasks) + 1), "task": task_text, "priority": priority})
    return tasks or None


# ── Clarifier §10 dạng JSON (L2) ────────────────────────────────────────────────

def _regen_roles_from_json(clarifier_output: str) -> list[str] | None:
    """Role cần regen từ block ```json {"regenerate": [{"role": ...}]}; None → fallback regex.

    Ưu tiên block nằm trong §10; không có thì lấy block cuối cùng của output có khóa
    "regenerate". Danh sách rỗng hợp lệ = "không cần regen". Chỉ giữ role thuộc
    _REGEN_ELIGIBLE_ROLES; tên role được chuẩn hoá qua _REGEN_ROLE_RE (alias "Backend"...).
    """
    section = _find_regen_section(clarifier_output)
    obj = _last_json_with_key(section, "regenerate") if section else None
    if obj is None:
        obj = _last_json_with_key(clarifier_output, "regenerate")
    if obj is None or not isinstance(obj.get("regenerate"), list):
        return None
    seen: set[str] = set()
    for item in obj["regenerate"]:
        name = item.get("role") if isinstance(item, dict) else item
        if not isinstance(name, str):
            continue
        key = name.strip().lower().replace(" ", "_").replace("-", "_")
        if key in _REGEN_ELIGIBLE_ROLES:
            seen.add(key)
            continue
        m = _REGEN_ROLE_RE.fullmatch(name.strip())
        if m and m.lastgroup:
            seen.add(m.lastgroup)
    return [r for r in WORKFLOW_STEPS if r in seen]
