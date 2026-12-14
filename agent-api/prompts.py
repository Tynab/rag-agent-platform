"""
prompts.py — Prompt template và hằng chuỗi dùng chung của SDLC workflow (L10)
============================================================================

Tách khỏi workflow.py để workflow.py chỉ còn điều phối. workflow.py re-export các tên cũ
(COMMON_AGENT_RULES, _PLAN_PROMPT_TMPL, _FILE_GEN_PROMPT_TMPL...) để import cũ vẫn chạy.

Ngôn ngữ: mọi tiêu đề section của context gửi LLM viết bằng TIẾNG ANH — khớp quy tắc 11
của COMMON_AGENT_RULES (output English-only). Tiêu đề tiếng Việt cũ khiến model nhỏ trả
lời lẫn tiếng Việt.
"""

from __future__ import annotations

from typing import Any

# Bộ quy tắc bắt buộc được chèn vào đầu system prompt của mọi agent.
# Đảm bảo hành vi nhất quán: không bịa thông tin, phân loại phát biểu,
# trích dẫn xuyên agent, ưu tiên chi tiết thay vì tóm tắt chung chung.
COMMON_AGENT_RULES: str = """\
Critical rules — apply to every response:
1. Use ONLY the provided User Input, Previous Agent Outputs, Required Tech Stack, and RAG Knowledge Base Context. Do not invent information from outside these sources.
2. Do not invent business requirements, APIs, database fields, UI screens, permissions, SLA rules, cost figures, or infrastructure config unless explicitly marked as [Proposed].
3. Classify important statements with one of these labels:
   - [Confirmed]: directly supported by input or context.
   - [Assumption]: reasonable inference, not explicitly stated — must be flagged.
   - [Open Question]: requires PO/PM/Tech confirmation before proceeding.
   - [Proposed]: suggested implementation option, not yet decided.
4. If information is missing, place it under Open Questions instead of silently filling the gap.
5. Do not repeat large sections from previous agents. Produce only the artifact owned by your role.
6. Keep IDs consistent across artifacts (req ID, user story ID, test case ID).
7. Prefer concise Markdown tables for implementation-ready outputs.
8. If sources are available in RAG context, reference the source file name in a Notes/Source column.
9. If actual source code is not provided, clearly label your output as Design Review, not Code Review. Do not invent file names, line numbers, or PR comments.
10. Complete sections in order. If context budget is exhausted before all sections are done, mark remaining sections as [Deferred — insufficient input] and stop cleanly. Do not produce partial sentences or half-filled tables.
11. LANGUAGE: Respond in English only. Do not write in Vietnamese, even if the user input or project context is in Vietnamese. All section headings, labels, table headers, and prose must be in English.
12. CROSS-AGENT CITATIONS: Whenever a decision, design choice, or data element traces back to a prior agent's output, cite it explicitly using the format "Agent §Section" (e.g., "per BA §3 FR-01", "per SA §3 /api/auth/login", "per TL §4 FE Task #3", "per Designer §5 Screen S-02"). Do NOT silently consume upstream information without citation.
13. INTRA-DOCUMENT LINKAGE: For every section in your output, add a brief note stating which other sections within this document it connects to, using "→ see §N" notation (e.g., "→ see §5 API Integration Map", "→ see §3 Component Breakdown"). This makes the dependency graph within your output explicit.
14. DEPTH OVER SUMMARY: Every section must contain complete, actionable, implementation-ready detail — not a summary or placeholder. Tables must have real data rows derived from the provided context. Bullet points must be specific (names, values, IDs), not generic descriptions. If you find yourself writing a generic statement like "handle errors appropriately", replace it with the exact error codes, HTTP statuses, and recovery actions required.
15. PLATFORM CONVENTIONS ARE BINDING: If the RAG Knowledge Base Context contains project-specific coding conventions, library names, naming rules, architectural patterns (e.g. three-seam pattern, scope=platform rows, Module Federation topology, tenantId-first index invariant), platform-provided shared modules (common-lib, guard decorators, base repositories), or Kafka topic names — treat ALL of these as HARD CONSTRAINTS that OVERRIDE generic best practices. Do not invent a new abstraction when the platform already provides one. Do not use a generic library when the platform mandates a specific one. Do not invent service names, Kafka topic names, route prefixes, port numbers, or decorator names — use only what the RAG context documents. If RAG documents a naming invariant (e.g. "tenantId is field #1 in every compound index"), apply it everywhere without exception.
16. UNAVAILABLE INPUTS: A previous agent output shown as "[UNAVAILABLE: <role> failed]" means that step failed. Do not guess its content — list what you would have needed from it under Open Questions.
"""

# ── Tiêu đề section của context (HỢP ĐỒNG với workflow._compact_context) ─────────
CTX_INPUT_HDR = "## Business Goal / Input Requirements\n"
CTX_DATE_HDR = "\n## Current Date\n"
CTX_STACK_HDR = "\n## Required Tech Stack\n"
CTX_DEP_HDR_PREFIX = "\n## Output of "
CTX_EXTRA_HDR = "\n## Additional Context\n"
CTX_RAG_HDR = "\n## Knowledge Base Context\n"
# Phần "thân" context (sau đề bài + ngày + tech stack) bắt đầu ở một trong các tiêu đề này.
CTX_BODY_HDRS: tuple[str, ...] = (CTX_DEP_HDR_PREFIX, CTX_EXTRA_HDR, CTX_RAG_HDR)

DATE_HINT_TMPL = (
    CTX_DATE_HDR
    + "{date} (month {month}, year {year}). Every timeline, sprint and milestone MUST start on "
    "or after this date. Never use a date in the past."
)
STACK_HINT_TMPL = (
    CTX_STACK_HDR
    + "The following technologies are MANDATORY. Do not propose alternatives unless explicitly "
    "asked.\n{stack_lines}"
)

# Gợi ý kiểu DB cho DBA / DA theo nosql/sql/both (xem workflow._detect_db_type).
DB_HINTS: dict[tuple[str, str], str] = {
    ("dba", "nosql"): (
        "\n## DB Schema: NoSQL Only\n"
        "The tech stack uses NoSQL only (MongoDB). Create Mongoose schema files (.ts). "
        "Do NOT create SQL DDL or CREATE TABLE. "
        "Use embedded documents and arrays instead of JOINs/foreign keys."
    ),
    ("dba", "sql"): (
        "\n## DB Schema: SQL Relational\n"
        "The tech stack uses a relational DB. Create SQL DDL with CREATE TABLE, "
        "FOREIGN KEY relationships and CREATE INDEX."
    ),
    ("dba", "both"): (
        "\n## DB Schema: Mixed (SQL + NoSQL)\n"
        "The tech stack uses both SQL and NoSQL. Create SQL DDL schema AND "
        "separate Mongoose models for each data store."
    ),
    ("da", "nosql"): (
        "\n## Data Analysis: NoSQL Only\n"
        "The tech stack uses MongoDB (NoSQL) only. Use the aggregation pipeline "
        "($match, $group, $project, $lookup). "
        "For cross-collection analysis: BE exports CSV first, DA reads the CSV with Python/pandas. "
        "Do NOT use SQL SELECT/FROM/WHERE."
    ),
    ("da", "sql"): (
        "\n## Data Analysis: SQL\n"
        "The tech stack uses a relational DB. Analyse with SQL queries using "
        "GROUP BY, window functions, aggregates and CTEs."
    ),
    ("da", "both"): (
        "\n## Data Analysis: Mixed (SQL + NoSQL)\n"
        "The tech stack uses both SQL and NoSQL (MongoDB). Analyse relational data with "
        "SQL queries (GROUP BY, window functions, CTEs) and document data with the "
        "MongoDB aggregation pipeline ($match, $group, $project, $lookup). "
        "State which data store each query runs on; NEVER mix SQL syntax into an "
        "aggregation pipeline. For cross-store analysis: export CSV and "
        "join with Python/pandas."
    ),
}

# Tiêu đề khối TL task board chèn vào context fallback single-call của coding role.
TL_FALLBACK_HDR = "\n\n## Team Lead Task Board — must cover\n"

# ── Planner (L1: structured output) ─────────────────────────────────────────────

# JSON schema truyền cho ChatOllama(format=...) — Ollama ép output đúng schema.
PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "description": {"type": "string"},
                    "language": {"type": "string"},
                },
                "required": ["filename", "description", "language"],
            },
        },
    },
    "required": ["files"],
}

# Template prompt gửi cho CODING_PLANNER_MODEL để lập kế hoạch danh sách file.
_PLAN_PROMPT_TMPL = """\
You are a {role_name}. Based on the task and tech stack, list the source code / config files you will create.
Return ONLY a JSON object (no prose, no markdown wrapper):
{{"files": [{{"filename": "src/components/Login.tsx", "description": "Login form component", "language": "typescript"}}]}}
Rules:
- Produce ONLY essential, non-trivial files. Minimum 2, maximum {max_files}. Do NOT pad to the limit — only list files that are truly needed.
- Use relative paths from project root.
- "language" must be a valid code fence name (typescript, python, yaml, sql, dockerfile, etc).
- "description" must name the Team Lead task(s) the file covers.
{tl_tasks_section}
{extra}
Task: {user_input}
Tech stack: {tech_stack}
Context summary:
{context_summary}
"""

# Hậu tố cho lần planner thử lại sau khi output không parse được (L1).
PLANNER_RETRY_SUFFIX = (
    "\nYour previous answer was not valid JSON. Answer again with ONLY the JSON object "
    '{"files": [...]} — no explanation, no code fence.\n'
)

# ── Sinh từng file (P3: context riêng cho từng file) ─────────────────────────────

# Template prompt gửi cho coding model để sinh nội dung một file cụ thể. {file_context}
# là khối context riêng của file (codegen_context.build_file_context) — có thể rỗng.
_FILE_GEN_PROMPT_TMPL = """\
Write the {language} source file: {filename}
Purpose: {description}
Tech stack: {tech_stack}
{extra}
{file_context}
Strict rules:
- Respond with one triple-backtick code block containing the file content.
  If the file itself contains ``` code blocks (e.g. a Markdown doc), wrap it in a ```` fence instead.
- Do not include author/date/version/license/copyright metadata headers.
- Do not repeat identical import lines or boilerplate blocks.
- Use ONLY the endpoints, entities and field names given in the context above; do not invent new ones.
- Match the depth in the guidance above: a SCAFFOLD leaves `// TODO:` markers for feature
  logic; a non-scaffold file must be complete and production-ready. Do not pad either way.
"""

FILEGEN_SYSTEM_SUFFIX = (
    "\n\nWhen generating a single file, output only the requested file content. "
    "Do not repeat other sections or produce a full project overview."
)

# Tiêu đề các phần của khối context từng file (tiếng Anh — quy tắc 11).
FILE_CTX_HDR = "## File context"
FILE_CTX_GOAL = "### Project goal (condensed)"
FILE_CTX_TASKS = "### Team Lead tasks this file covers"
FILE_CTX_SA = "### Relevant API contracts / architecture (SA)"
FILE_CTX_DBA = "### Relevant data model (DBA)"
FILE_CTX_UPSTREAM = "### Relevant upstream outputs"
FILE_CTX_RAG = "### Knowledge base excerpts for this file"

# ── Hợp đồng JSON cho TL và Clarifier (L2) ───────────────────────────────────────

TL_BOARD_JSON_INSTRUCTION = """
11. Machine-readable task boards (MANDATORY, last) — after section 10, output exactly one fenced ```json block with the SAME tasks as sections 4–7:
```json
{"task_boards": {"fe": [{"id": "FE-01", "task": "Set up routing", "priority": "P0"}], "mobile": [], "be": [], "dba": []}}
```
Use the keys fe, mobile, be, dba; ids and task names must match the tables exactly. No prose inside the block.
"""

CLARIFIER_REGEN_JSON_INSTRUCTION = """\
    After the table, output exactly one fenced ```json block that repeats the table in machine-readable form (role ids: fe, mobile, be, dba, da, tech_lead, devsecops):
    ```json
    {"regenerate": [{"role": "be", "reason": "Missing POST /api/orders handler"}]}
    ```
    Use {"regenerate": []} when nothing needs re-generation.
"""
