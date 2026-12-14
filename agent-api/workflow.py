"""
workflow.py — Bộ điều phối SDLC workflow 15 bước dùng LangGraph
================================================================

Mô tả
-----
Module trung tâm xây dựng và vận hành LangGraph StateGraph cho toàn bộ pipeline
SDLC. Mỗi bước (node) trong đồ thị tương ứng một AgentConfig từ agents.py.

Cấu trúc đồ thị (tuần tự nghiêm ngặt)
--------------------------------------
    ba → pm → sa → ta → designer → tl → fe → mobile → dba → be
    → da → tech_lead → tester → devsecops → clarifier → END

Module liên quan (L10 — tách khỏi workflow.py; workflow.py re-export tên cũ)
-----------------------------------------------------------------------------
    prompts.py          prompt template + hằng chuỗi (COMMON_AGENT_RULES, tiêu đề context
                        tiếng Anh, template planner / sinh file, hợp đồng JSON TL/Clarifier)
    parsers.py          parse TL task board, Clarifier §10, JSON planner, <think>, code fence
    task_tracking.py    đối chiếu TL task ↔ file (một nguồn logic coverage) + khối tóm tắt
    codegen_context.py  context theo token cho từng file / planner / output phụ thuộc
    rag_client.py       truy vấn RAG theo role + POST /retrieve (timeout, Bearer token)
    resilience.py       retry/backoff, circuit breaker, hủy/hạn chót, StepResult, metric bước
    static_checks.py    kiểm tra tĩnh offline cho file sinh ra (JSON/YAML/Python/Docker/K8s/CI)
    token_budget.py     bộ ước lượng token DÙNG CHUNG (không tải tokenizer)
    regen.py            vòng regen của Clarifier (gọi từ app.py)

Vòng đời mỗi node
-----------------
  0. Resume (M10): role nằm trong state["skip_roles"] và đã có output đã lưu → trả lại
     output đó, không gọi LLM.
  1. Tổng hợp context — _build_context_parts(): đề bài, ngày hiện tại (planning roles),
     tech stack, output agent phụ thuộc ĐÃ RÚT GỌN THEO TOKEN (codegen_context.
     condense_dep_output: khối "## Output Summary" + đầu + đuôi; Clarifier/Tester/review
     roles giữ thêm section lỗi sinh file / checklist / static checks), extra_context, RAG.
     Bước phụ thuộc đã THẤT BẠI không được đưa nội dung lỗi vào prompt — thay bằng marker
     "[UNAVAILABLE: <role> failed]" (P4).
  2. RAG (tùy chọn) — rag_client.build_queries(): ý định ngắn của role + đề bài rút gọn
     (+ endpoint/thực thể từ output SA/DBA/BA), nhiều truy vấn gộp + khử trùng lặp (M13).
  3. Gọi LLM — mọi lời gọi đi qua llm.invoke_llm(): retry + backoff + jitter cho lỗi hạ
     tầng, circuit breaker theo run, kiểm tra hủy/hạn chót trước mỗi lần thử (P4, M9),
     num_predict kẹp theo prompt ước lượng (M7), metric token/độ trễ (M14).
       Coding roles (AgentConfig.mode == "codegen"): _generate_artifacts_multi_turn()
         Pha 1: planner (CODING_PLANNER_MODEL, Ollama structured output — L1) nhận context
                theo ngân sách PLANNER_CONTEXT_TOKENS + toàn bộ TL task board.
         Pha 2: sinh từng file với khối context RIÊNG của file (P3 — codegen_context.
                build_file_context: đề bài rút gọn, TL task của file, đoạn SA/DBA liên
                quan, output upstream liên quan, chunk RAG riêng cho file; ngân sách
                FILEGEN_CONTEXT_TOKENS). Còn TL task chưa cover → follow-up pass.
         Giữa các file: kiểm tra hủy/hạn chót; hết giờ → dừng, trả output một phần.
         Kết thúc: khối "## Output Summary" (M8) ở đầu, section lỗi sinh file, section
                "⚠️ Static checks" (M14), Task Completion Checklist (✅ Done chỉ khi file
                sinh thành công VÀ nội dung có bằng chứng từ khóa).
       Role còn lại: _call_agent() — một lần gọi (+ retry khi output quá ngắn).
  4. Kết quả: StepResult (ok/output/error/metrics) → node trả step_outputs[role] (CHUỖI,
     tương thích UI: bước lỗi bắt đầu "[LỖI trong {role}]") + step_meta[role] (ok, error,
     metrics, static_checks...). Luồng điều khiển dùng step_meta[role]["ok"].

Tín hiệu dừng (resilience.WorkflowInterrupted — BaseException)
--------------------------------------------------------------
    WorkflowCancelled / WorkflowDeadlineExceeded / CircuitOpenError đi xuyên qua mọi
    `except Exception` của node và thoát khỏi graph.stream(); app.py map thành
    cancelled / completed+timeout / failed.

Quản lý State (LangGraph TypedDict + reducers)
----------------------------------------------
    step_outputs   : Annotated[dict, operator.or_]   {role: output}
    step_meta      : Annotated[dict, operator.or_]   {role: StepResult.meta()}
    completed_steps: Annotated[list, operator.add]
    run_id         : khóa tra RunContext (hủy/hạn chót/breaker) — resilience.get_run().
    skip_roles     : role đã hoàn thành trước khi restart (resume, M10).

Lỗi sinh file (artifact roles)
-------------------------------
    _generate_one_file() raise FileGenerationError (lỗi gọi LLM hoặc nội dung rỗng).
    File lỗi KHÔNG được ghi thành section "### FILE:" và KHÔNG tính là cover TL task.
    Output role có section FILE_GEN_ERRORS_HEADER liệt kê từng file lỗi. Không file nào
    sinh được → output bắt đầu "[LỖI trong {role}]" và bước được đánh dấu thất bại.

Hàm xuất khẩu công khai
-----------------------
    get_workflow()                             → CompiledGraph đã compile
    run_single_step(role, ...) → str | StepResult
    _parse_clarifier_regen_list(text) → list   → parse §10 (re-export từ parsers.py)
"""

import logging
import operator
import os
import re
import threading
from datetime import datetime
from typing import Annotated, Any, TypedDict

import agent_metrics
import rag_client
import requests  # noqa: F401 — test vá workflow.requests.post (rag_client dùng cùng module)
from agents import AGENTS, MAX_PREV_OUTPUT_CHARS, WORKFLOW_STEPS, AgentConfig
from artifacts import fence_for
from codegen_context import (  # noqa: F401 — FILEGEN_* re-export
    FILEGEN_CONTEXT_TOKENS,
    FILEGEN_RAG_TOP_K,
    PLANNER_CONTEXT_TOKENS,
    CodegenInputs,
    build_file_context,
    compact_context_tokens,
    condense_dep_output,
    dep_tokens_from_chars,
    is_failed_output,
)
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from llm import (
    filegen_reasoning,
    hit_token_cap,
    invoke_llm,
    is_reasoning_model,
    make_chat,
    num_predict_for,
)

# Re-export (L10): tên cũ của workflow.py nay nằm ở parsers.py / prompts.py / task_tracking.py.
from parsers import (  # noqa: F401
    _MD_FENCE_LANGS,
    _REGEN_ELIGIBLE_ROLES,
    _REGEN_ROLE_RE,
    _TL_ROLE_SECTIONS,
    _extract_json_array,
    _extract_tl_tasks,
    _find_regen_section,
    _find_tl_section,
    _parse_clarifier_regen_list,
    _strip_code_fence,
    _strip_thinking,
    parse_planner_files,
)
from prompts import (  # noqa: F401
    _FILE_GEN_PROMPT_TMPL,
    _PLAN_PROMPT_TMPL,
    COMMON_AGENT_RULES,
    CTX_BODY_HDRS,
    CTX_DEP_HDR_PREFIX,
    CTX_EXTRA_HDR,
    CTX_INPUT_HDR,
    CTX_RAG_HDR,
    CTX_STACK_HDR,
    DATE_HINT_TMPL,
    DB_HINTS,
    FILEGEN_SYSTEM_SUFFIX,
    PLANNER_JSON_SCHEMA,
    PLANNER_RETRY_SUFFIX,
    STACK_HINT_TMPL,
    TL_FALLBACK_HDR,
)
from resilience import (
    StepFailedError,  # noqa: F401 — re-export cho app.py
    StepResult,
    WorkflowDeadlineExceeded,
    WorkflowInterrupted,
    current_run,
    current_step,
    get_run,
    is_infra_error,
    step_scope,
    unavailable_marker,
    use_run,
)
from static_checks import check_files, findings_section
from task_tracking import (
    build_output_summary,
    build_task_checklist,
    count_todo_markers,
    find_uncovered_tasks,
)
from token_budget import estimate_tokens, tokens_to_chars, truncate_to_tokens

logger = logging.getLogger("agent-workflow")

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434")
RAG_API_URL: str = os.environ.get("RAG_API_URL", "http://rag-api:8090")
RAG_TOP_K: int = int(os.environ.get("RAG_TOP_K", "5"))
# Kích thước context window (token) gửi cho Ollama mỗi lần gọi LLM.
# Tăng giá trị này nếu model hỗ trợ window lớn hơn (ví dụ: 65536).
OLLAMA_NUM_CTX: int = int(os.environ.get("OLLAMA_CONTEXT_LENGTH", "32768"))
# Timeout (giây) của POST /retrieve — xem rag_client (RAG_RETRIEVE_TIMEOUT, fallback RAG_TIMEOUT).
RAG_TIMEOUT: float = rag_client.RAG_RETRIEVE_TIMEOUT

# Model nhẹ chuyên lập kế hoạch danh sách file cần sinh — dùng chat model,
# không phải coding model, vì nhiệm vụ là phân tích task rồi xuất JSON.
CODING_PLANNER_MODEL: str = os.environ.get(
    "CODING_PLANNER_MODEL",
    "granite4.1:8b",
)
# Giới hạn số file tối đa mỗi coding agent được phép sinh ra trong một workflow.
_MAX_FILES_PER_ROLE: int = int(os.environ.get("MAX_FILES_PER_ROLE", "6"))

# Ngân sách token phần đề bài trong prompt planner (thay cho user_input[:500] cũ).
PLANNER_INPUT_TOKENS: int = int(os.environ.get("PLANNER_INPUT_TOKENS", "600"))
# Ngân sách token của RAG context chèn vào context của một bước (≈ 3.000 ký tự cũ).
RAG_CONTEXT_TOKENS: int = dep_tokens_from_chars(MAX_PREV_OUTPUT_CHARS)


# ── Trạng thái LangGraph ───────────────────────────────────────────────────────────

class SDLCState(TypedDict, total=False):
    """Trạng thái dùng chung được truyền qua các LangGraph node."""

    project: str | None           # Tên project để lọc RAG collection (ví dụ: "yanlib"). Null = tìm tất cả.
    user_input: str               # Mục tiêu kinh doanh hoặc yêu cầu gốc từ người dùng — được truyền qua toàn pipeline.
    rag_enabled: bool             # True = mỗi agent gọi RAG API để lấy context từ knowledge base.
    rag_top_k: int                # Số chunk trả về mỗi lần gọi POST /retrieve của rag-api.
    rag_api_url: str              # URL của rag-api service (ví dụ: http://rag-api:8090).
    ollama_base_url: str          # URL của Ollama server (ví dụ: http://ollama:11434).

    # LangGraph reducer operator.or_: mỗi node trả về {role: output},
    # LangGraph gộp vào dict tổng bằng cách cập nhật (không ghi đè toàn bộ).
    step_outputs: Annotated[dict[str, str], operator.or_]

    # {role: StepResult.meta()} — ok / error / metrics / static_checks (P4, M14).
    step_meta: Annotated[dict[str, dict[str, Any]], operator.or_]

    # LangGraph reducer operator.add: mỗi node nối thêm [role] vào list.
    completed_steps: Annotated[list[str], operator.add]

    tech_stack: list[str] | None    # Danh sách công nghệ bắt buộc.

    error: str | None             # Lỗi gần nhất của một bước. Workflow vẫn chạy tiếp.

    run_id: str                   # Khóa RunContext (hủy / hạn chót / circuit breaker).
    skip_roles: list[str]         # Resume (M10): role đã xong trước restart — dùng lại output.


# ── Hàm tiện ích ───────────────────────────────────────────────────────────────────

def _query_rag(rag_api_url: str, question: str, project: str | None, top_k: int) -> str:
    """Gọi POST /retrieve của rag-api; trả context thô hoặc "" khi lỗi (không dừng workflow).

    Ủy quyền cho rag_client.query_rag (timeout RAG_RETRIEVE_TIMEOUT, Bearer RAG_API_TOKEN).
    """
    return rag_client.query_rag(rag_api_url, question, project, top_k)


def _truncate(text: str, max_chars: int = MAX_PREV_OUTPUT_CHARS) -> str:
    """Cắt ngắn text về tối đa max_chars ký tự (giữ đầu, không marker)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


# Tiêu đề section do _build_context_parts() sinh ra (prompts.CTX_*). _compact_context()
# dùng chúng để tách phần "đề bài" (user input + ngày + tech stack) khỏi phần thân.
_CTX_STACK_HDR = CTX_STACK_HDR
_CTX_BODY_HDRS: tuple[str, ...] = CTX_BODY_HDRS


def _compact_context(context: str, max_chars: int) -> str:
    """Rút gọn context về tối đa *max_chars* ký tự nhưng GIỮ phần đề bài ở đầu.

    Thứ tự ưu tiên:
      1. Block tech stack (ngắn, bắt buộc).
      2. User input — phần đề bài chiếm tối đa ~60% ngân sách nếu có phần thân.
      3. Đuôi phần thân (output agent gần nhất, RAG, gợi ý DB) lấp phần còn lại.
    """
    if len(context) <= max_chars:
        return context
    body_starts = [i for i in (context.find(h) for h in _CTX_BODY_HDRS) if i != -1]
    head_end = min(body_starts) if body_starts else len(context)
    head, body = context[:head_end], context[head_end:]

    head_budget = max_chars * 3 // 5 if body else max_chars
    if len(head) > head_budget:
        stack_idx = head.find(_CTX_STACK_HDR)
        stack = head[stack_idx:][: head_budget // 2] if stack_idx != -1 else ""
        keep = head_budget - len(stack)
        if stack_idx != -1:
            keep = min(keep, stack_idx)
        head = head[:keep] + stack

    tail_budget = max_chars - len(head) - 1
    if tail_budget <= 0 or not body:
        return head[:max_chars]
    return head + "\n" + body[-tail_budget:]


def _compact_context_tokens(context: str, max_tokens: int) -> str:
    """_compact_context theo ngân sách TOKEN (token_budget.estimate_tokens)."""
    return compact_context_tokens(context, max_tokens, _compact_context)


def _get_num_ctx(model: str) -> int:
    """Context window (token) cho *model*: codegemma:2b kẹp 4.096, còn lại OLLAMA_NUM_CTX."""
    if "codegemma:2b" in model.lower():
        return min(4096, OLLAMA_NUM_CTX)
    return OLLAMA_NUM_CTX


# ── Bảng per-role — DẪN XUẤT từ AgentConfig (agents.py là nguồn sự thật duy nhất) ──

_PER_DEP_CHARS: dict[str, int] = {
    role: cfg.per_dep_chars for role, cfg in AGENTS.items() if cfg.per_dep_chars is not None
}
_DATE_HINT_ROLES: frozenset[str] = frozenset(
    role for role, cfg in AGENTS.items() if cfg.wants_date_hint
)
_DB_HINT_ROLES: frozenset[str] = frozenset(
    role for role, cfg in AGENTS.items() if cfg.wants_db_hint
)

# Ngân sách context planner — theo token (PLANNER_CONTEXT_TOKENS); hằng ký tự cũ giữ
# để tương thích (quy đổi bằng bộ ước lượng chung).
_PLAN_CTX_CHARS = tokens_to_chars(PLANNER_CONTEXT_TOKENS)
_REVIEW_CTX_CHARS = 1_500

_REVIEW_ROLES: frozenset[str] = frozenset(
    role for role, cfg in AGENTS.items() if cfg.review_context
)
# Role đọc lại kết quả của coding role: context phụ thuộc giữ nguyên section lỗi sinh
# file / checklist / static checks (M8 — Clarifier phải thấy lỗi sinh file và checklist).
_REVIEW_SECTION_ROLES: frozenset[str] = _REVIEW_ROLES | {"clarifier", "tester"}

_ARTIFACT_ROLES: frozenset[str] = frozenset(
    role for role, cfg in AGENTS.items() if cfg.mode == "codegen"
)





# Ngân sách ký tự cho danh sách TL task chèn vào prompt planner / fallback single-call.
# Planner chạy num_ctx 8.192 token với PLANNER_NUM_PREDICT mặc định 2.048 (×2 headroom
# khi CODING_PLANNER_MODEL là reasoning model) → prompt còn ~4.000 token; 3.000 ký tự
# task ≈ 800–1.000 token, cộng phần còn lại của prompt (~3.500 ký tự) vẫn dư.
_TL_TASKS_PROMPT_CHARS = 3_000
# Độ rộng sàn khi buộc phải cắt chữ task. Coverage (task_tracking.files_covering) khớp từ
# khóa của TOÀN BỘ chữ task với filename + description planner trả về → cắt quá ngắn
# khiến planner không thấy từ khóa và task bị coi là chưa cover.
_TL_TASK_MIN_CHARS = 40


def _tl_task_width(texts: list[str], budget: int, overhead: int) -> int:
    """Độ rộng lớn nhất W sao cho Σ min(len(task), W) + overhead mỗi dòng <= *budget*.

    Chỉ task DÀI HƠN W bị cắt — task ngắn giữ nguyên, phần ngân sách chúng không dùng
    nhường cho task dài. Không cần cắt → trả về độ dài task dài nhất. Không W nào vừa
    → _TL_TASK_MIN_CHARS (danh sách có thể vượt budget; xem _format_tl_task_lines).
    """
    def total(width: int) -> int:
        return sum(min(len(t), width) + overhead for t in texts)

    longest = max(len(t) for t in texts)
    if total(longest) <= budget:
        return longest
    lo, hi = _TL_TASK_MIN_CHARS, longest      # tìm nhị phân W lớn nhất còn vừa budget
    if total(lo) > budget:
        return lo
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if total(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _format_tl_task_lines(
    tasks: list[dict], budget: int = _TL_TASKS_PROMPT_CHARS, bullet: str = "  - ",
) -> str:
    """Định dạng TOÀN BỘ *tasks* thành danh sách bullet vừa ngân sách *budget* ký tự.

    Cắt CHỮ của task thay vì cắt DANH SÁCH: tl_tasks[:15] cũ làm board > 15 task luôn
    "chưa hoàn thành" vì checklist và follow-up đối chiếu với mọi task nhưng planner
    chỉ thấy 15 task đầu. Danh sách vừa budget → giữ nguyên mọi task; không vừa → chỉ
    cắt các task dài nhất về cùng một độ rộng (_tl_task_width, đánh dấu "…").

    Board quá lớn (độ rộng chạm sàn _TL_TASK_MIN_CHARS) có thể vượt *budget*; chỉ khi
    vượt gấp đôi — vài trăm task, ngoài khả năng của một lần plan — mới bỏ các task
    cuối và ghi rõ số task bị lược để prompt planner không tràn num_ctx.
    """
    if not tasks:
        return ""
    texts = [" ".join(str(task.get("task", "")).split()) for task in tasks]
    width = _tl_task_width(texts, budget, len(bullet) + 1)
    lines: list[str] = []
    used = 0
    for i, text in enumerate(texts):
        if len(text) > width:
            text = text[: width - 1].rstrip() + "…"
        line = bullet + text
        if used + len(line) + 1 > 2 * budget:
            lines.append(f"{bullet}… (+{len(tasks) - i} more Team Lead tasks not listed)")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)



def _stack_tokens(tech_stack: list[str] | None) -> set[str]:
    """Chuẩn hoá tech_stack thành tập token để so khớp theo TỪ thay vì chuỗi con.

    - Lowercase, tách mỗi mục theo khoảng trắng và dấu phân cách (, ; / + ( ) | : _ -).
    - Bỏ hậu tố ".js"/"js" và số phiên bản: "NestJS" → "nest", "Vue3" → "vue",
      "python3.12" → "python", "go1.22" → "go", "mysql8" → "mysql".
    - Thêm cặp từ liền kề trong cùng một mục: "react native", "spring boot", "sql server".
    Nhờ vậy "go" không còn khớp nhầm "mongodb"/"argocd"/"django" và "java" không
    khớp "javascript".
    """
    tokens: set[str] = set()
    for item in tech_stack or []:
        words: list[str] = []
        for raw in re.split(r"[\s,;/+()|:_\-]+", str(item).lower()):
            word = re.sub(r"\.?js$", "", raw) if len(raw) > 2 else raw
            word = re.sub(r"@?v?\d+(?:\.\d+)*$", "", word) or word
            if word:
                words.append(word)
        tokens.update(words)
        tokens.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return tokens


# DB chính (primary store) vs. DB phụ trợ (cache/search). Redis/Elasticsearch/Memcached
# đi kèm một SQL DB là cache/search — KHÔNG biến project thành "both" (sinh Mongoose thừa).
_NOSQL_PRIMARY_KW: frozenset[str] = frozenset(
    {"mongodb", "mongo", "mongoose", "nosql", "dynamodb", "cassandra", "firestore", "couchdb"}
)
_NOSQL_AUX_KW: frozenset[str] = frozenset({"redis", "elasticsearch", "memcached"})
_SQL_KW: frozenset[str] = frozenset(
    {"postgresql", "postgres", "mysql", "sql server", "sqlite", "mssql", "oracle", "mariadb"}
)


def _detect_db_type(tech_stack: list[str] | None) -> str:
    """Nhận diện loại cơ sở dữ liệu từ danh sách tech_stack.

    Trả về:
        'nosql'   — chỉ có NoSQL (MongoDB, DynamoDB, Cassandra...)
        'sql'     — chỉ có SQL (PostgreSQL, MySQL, SQL Server, SQLite...)
        'both'    — có cả SQL và NoSQL chính
        'unknown' — không nhận diện được hoặc tech_stack trống

    Redis/Elasticsearch/Memcached là store phụ trợ (cache/search): chỉ tính là NoSQL
    khi stack KHÔNG có DB chính nào khác (ví dụ stack chỉ có Redis).
    Kết quả được dùng để chọn đúng extra_instruction cho DBA và DA agent.
    """
    if not tech_stack:
        return "unknown"
    tokens    = _stack_tokens(tech_stack)
    has_sql   = bool(tokens & _SQL_KW)
    has_nosql = bool(tokens & _NOSQL_PRIMARY_KW) or (not has_sql and bool(tokens & _NOSQL_AUX_KW))
    if has_nosql and has_sql:
        return "both"
    if has_nosql:
        return "nosql"
    if has_sql:
        return "sql"
    return "unknown"






def _file_section(filename: str, language: str, content: str) -> str:
    """Ghép một section ### FILE: cho output markdown của coding role.

    Fence bọc ngoài lấy từ fence_for() — dài hơn mọi fence bên trong content — để
    file markdown chứa ```bash không bị artifacts.py/marked.js đóng block giữa chừng (F4).
    """
    fence = fence_for(content)
    return f"\n### FILE: {filename}\n{fence}{language}\n{content}\n{fence}\n"


class FileGenerationError(Exception):
    """Sinh một file thất bại: lỗi gọi LLM (timeout, mất kết nối, model chưa pull...)
    hoặc model không trả về nội dung dùng được (rỗng sau khi bóc <think>/fence).

    Thay cho chuỗi "// Error generating ..." cũ — chuỗi đó từng bị lưu thành nội dung
    file nguồn và bước vẫn được tính là thành công.
    """

    def __init__(self, filename: str, reason: str) -> None:
        super().__init__(f"{filename}: {reason}")
        self.filename = filename
        self.reason = reason


class EmptyAgentOutputError(RuntimeError):
    """Bước báo cáo (_call_agent) không nhận được nội dung nào sau cả lần gọi chính lẫn
    lần retry — thường do chạm trần REPORT_NUM_PREDICT khi model reasoning còn đang
    <think>, hoặc model nhỏ bị tràn context.

    Raise thay vì trả "" để node LangGraph ghi "[LỖI trong {role}] ..." + error, và
    vòng regen của Clarifier giữ nguyên output cũ thay vì ghi đè bằng chuỗi rỗng.
    """


# Tiêu đề section liệt kê file sinh lỗi trong output của coding role. HỢP ĐỒNG với UI
# (static/workflow.html) và runtime (app.py): giữ nguyên từng byte — "\u26a0\ufe0f" là
# emoji ⚠️ (U+26A0 + variation selector U+FE0F).
FILE_GEN_ERRORS_HEADER = "\n## \u26a0\ufe0f File generation errors\n"
# Độ dài tối đa của mô tả lỗi mỗi file trong section trên.
_FILE_ERR_MAX_CHARS = 200
_FILE_DIRECTIVE_RE = re.compile(r"#+\s*FILE:", re.IGNORECASE)


def _one_line(text: str, max_chars: int) -> str:
    """Thu text về MỘT dòng an toàn để nhúng vào markdown của output role.

    Gộp khoảng trắng/xuống dòng, thay backtick (không mở được code fence hay inline
    code lệch cặp), vô hiệu directive "### FILE:" (artifacts.py không nhận nhầm thành
    file), rồi cắt còn *max_chars* ký tự.
    """
    flat = " ".join(str(text).split()).replace("`", "'")
    flat = _FILE_DIRECTIVE_RE.sub("FILE:", flat)
    return flat if len(flat) <= max_chars else flat[: max_chars - 1] + "…"


def _short_error(exc: BaseException) -> str:
    """Mô tả lỗi ngắn gọn một dòng: "TênException: thông điệp"."""
    msg = str(exc)
    return _one_line(f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__, _FILE_ERR_MAX_CHARS)


def _file_errors_section(failed: dict[str, str]) -> str:
    """Section liệt kê file sinh lỗi (bắt đầu đúng bằng FILE_GEN_ERRORS_HEADER).

    *failed*: filename → lỗi ngắn. Viết tiếng Anh vì output role là context cho
    agent phía sau (Tech Lead, Tester, Clarifier) — Clarifier có thể đề xuất re-gen.
    """
    lines = [
        "The following planned files could not be generated and were NOT saved as artifacts:",
        "",
    ]
    lines += [
        f"- `{_one_line(name, 200)}` — {_one_line(err, _FILE_ERR_MAX_CHARS)}"
        for name, err in failed.items()
    ]
    return FILE_GEN_ERRORS_HEADER + "\n".join(lines) + "\n"


# Cú pháp comment (mở, đóng) cho marker cắt lặp của _deloop(), tra theo language của
# planner hoặc đuôi file. None = định dạng không có comment (JSON) hoặc không có một cú
# pháp an toàn cho cả file (Vue/Svelte trộn HTML + script, MDX) → cắt lặp nhưng KHÔNG
# chèn marker. Ngôn ngữ không có trong bảng (kể cả "text") cũng không chèn marker.
_CMT_SLASH = ("// ", "")
_CMT_HASH = ("# ", "")
_CMT_DASH = ("-- ", "")
_CMT_CSS = ("/* ", " */")
_CMT_HTML = ("<!-- ", " -->")
_COMMENT_STYLES: dict[str, tuple[str, str] | None] = {
    **dict.fromkeys((
        "typescript", "ts", "tsx", "mts", "cts", "javascript", "js", "jsx", "mjs", "cjs",
        "java", "kotlin", "kt", "kts", "swift", "dart", "go", "golang", "rust", "rs",
        "c", "h", "cpp", "c++", "cc", "hpp", "cs", "csharp", "c#", "scala", "groovy",
        "gradle", "scss", "less", "proto", "protobuf", "prisma", "php",
    ), _CMT_SLASH),
    **dict.fromkeys((
        "python", "py", "yaml", "yml", "bash", "sh", "shell", "zsh", "dockerfile", "docker",
        "toml", "ini", "cfg", "conf", "nginx", "env", "dotenv", "properties", "ruby", "rb",
        "perl", "pl", "r", "hcl", "terraform", "tf", "tfvars", "makefile", "make", "mk",
        "cmake", "powershell", "ps1", "graphql", "gql", "elixir", "ex", "exs",
    ), _CMT_HASH),
    **dict.fromkeys((
        "sql", "psql", "pgsql", "plsql", "mysql", "postgresql", "postgres", "tsql", "sqlite",
        "lua", "haskell", "hs", "elm",
    ), _CMT_DASH),
    "css": _CMT_CSS,
    **dict.fromkeys(("html", "htm", "xml", "svg", "xaml", "xsd", "markdown", "md"), _CMT_HTML),
    **dict.fromkeys(("json", "jsonc", "json5", "jsonl", "ndjson", "ipynb", "vue", "svelte", "mdx"), None),
}
_TRUNCATED_MARKER = "... (repeated pattern truncated)"


def _comment_style(language: str, filename: str = "") -> tuple[str, str] | None:
    """Cú pháp comment cho marker của _deloop: theo *language*, rồi tới tên/đuôi *filename*.

    language của planner là chuỗi tự do (mặc định "text") nên khi không nhận ra thì tra
    theo tên file (Dockerfile, Makefile, .env, đuôi .yml...). File đuôi JSON không bao
    giờ có marker dù language nói gì — JSON không có comment.
    """
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
    ext = name.rsplit(".", 1)[-1] if "." in name.lstrip(".") else ""
    if ext in ("json", "jsonc", "json5", "jsonl", "ndjson", "ipynb"):
        return None
    words = language.strip().lower().split()
    lang = words[0] if words else ""
    if lang in _COMMENT_STYLES:
        return _COMMENT_STYLES[lang]
    if name in ("dockerfile", "makefile") or name.startswith(("dockerfile.", ".env")) \
            or name.endswith(".dockerfile") or name in (".gitignore", ".dockerignore"):
        return _CMT_HASH
    return _COMMENT_STYLES.get(ext)


def _deloop(text: str, language: str = "", max_repeats: int = 8, *, filename: str = "") -> str:
    """Cắt ngắn các đoạn dòng lặp lại liên tiếp để giảm thiểu lỗi vòng lặp của model.

    Một số coding model nhỏ có xu hướng lặp lại cùng một dòng code (thường là
    import hoặc boilerplate) hàng trăm lần. Hàm này giới hạn tối đa max_repeats
    lần lặp liên tiếp rồi thêm một dòng marker truncation.

    Marker là COMMENT đúng cú pháp của *language* (fallback theo *filename*), thụt lề
    như dòng bị lặp: "# ..." cho YAML/Python, "-- ..." cho SQL, "<!-- ... -->" cho
    Markdown/HTML... — marker "//" cố định cũ làm hỏng file YAML/Python/SQL/Markdown.
    JSON / ngôn ngữ không rõ → không chèn marker (chỉ cắt), file vẫn hợp lệ.
    """
    style = _comment_style(language, filename)
    lines = text.split("\n")
    out: list[str] = []
    prev: str | None = None
    count = 0
    for ln in lines:
        key = ln.rstrip()
        if key and key == prev:
            count += 1
            if count <= max_repeats:
                out.append(ln)
            elif count == max_repeats + 1 and style is not None:
                indent = ln[: len(ln) - len(ln.lstrip())]
                out.append(f"{indent}{style[0]}{_TRUNCATED_MARKER}{style[1]}")
        else:
            prev  = key
            count = 1
            out.append(ln)
    return "\n".join(out)


def _compute_extra_instruction(role: str, tech_stack: list[str] | None) -> str:
    """Sinh câu lệnh bổ sung (extra instruction) đặc thù theo role và tech stack.

    Câu lệnh này được chèn vào planning prompt và file-gen prompt để hướng dẫn
    coding model dùng đúng framework, ngôn ngữ và pattern phù hợp với tech stack.
    Ví dụ: DBA + NoSQL → dùng Mongoose, không dùng SQL DDL.
    """
    if not tech_stack:
        if role == "tech_lead":
            return (
                "Write ARCHITECTURE.md or INTEGRATION.md with technical review, "
                "integration decisions, code standards, and specific code change recommendations."
            )
        return ""

    # So khớp theo token (không theo chuỗi con) — xem _stack_tokens.
    tokens   = _stack_tokens(tech_stack)
    db_type  = _detect_db_type(tech_stack)

    if role == "dba":
        if db_type == "nosql":
            return (
                "Use MongoDB Mongoose models (TypeScript .ts files). "
                "NO SQL CREATE TABLE or DDL. "
                "Embedded documents and arrays instead of FK/JOINs."
            )
        if db_type == "sql":
            return "Use SQL DDL with CREATE TABLE, FOREIGN KEY references, and CREATE INDEX."
        if db_type == "both":
            return (
                "Create both SQL DDL (schema.sql) AND Mongoose models (.ts). "
                "SQL for relational data, MongoDB for document data."
            )

    # SCAFFOLD mode cho engineer roles (fe/mobile/be): chỉ DỰNG KHUNG codebase —
    # imports, types, signatures, config, wiring — với marker `// TODO: implement`
    # nơi feature logic sẽ được dev "vibe code" trong IDE. KHÔNG viết business logic.
    # (DBA giữ schema thật vì là nền tảng; devsecops giữ infra thật.)
    _scaffold = (
        " — SCAFFOLD ONLY: imports, types/props, signatures, config and route/DB/auth "
        "wiring, with `// TODO: implement` markers where feature logic goes. Do NOT write "
        "business logic or full markup. No license headers."
    )

    if role == "fe":
        if "vue" in tokens:
            fw = "Vue 3 component (Composition API, TypeScript, template)"
        elif "angular" in tokens:
            fw = "Angular component (TypeScript, decorators, template)"
        elif tokens & {"svelte", "sveltekit"}:
            fw = "Svelte component (TypeScript, reactive syntax)"
        else:
            fw = "React/TypeScript component (JSX, hooks, typed props)"
        return "Scaffold a " + fw + _scaffold

    if role == "mobile":
        if tokens & {"react native", "expo"}:
            fw = "React Native component (TypeScript, JSX, StyleSheet)"
        elif tokens & {"flutter", "dart"}:
            fw = "Flutter/Dart widget"
        else:
            fw = "Flutter/Dart widget or React Native component"
        return "Scaffold a " + fw + _scaffold

    if role == "be":
        # Framework ghi rõ thắng ngôn ngữ trần: ["nestjs", "python"] → NestJS
        # (python thường dành cho DA/ML); NestJS trước Express vì Nest chạy trên Express.
        # Chỉ có ngôn ngữ → framework mặc định của ngôn ngữ đó; không gì khớp → NestJS.
        be_rules: tuple[tuple[set[str], str], ...] = (
            ({"fastapi"}, "FastAPI router + Pydantic models (async)"),
            ({"django"}, "Django/DRF view + serializers"),
            ({"flask"}, "Flask route + request parsing"),
            ({"nest"}, "NestJS controller + service + DTO"),
            ({"express"}, "Express.js route + TypeScript types"),
            ({"spring", "springboot"}, "Spring Boot controller + service (annotated)"),
            ({"python"}, "FastAPI router + Pydantic models (async)"),
            ({"java", "kotlin"}, "Spring Boot controller + service (annotated)"),
            ({"go", "golang"}, "Go HTTP handler + struct types"),
        )
        fw = next((f for kws, f in be_rules if tokens & kws), "NestJS controller + service + DTO")
        return "Scaffold a " + fw + _scaffold

    if role == "devsecops":
        return (
            "Write real Kubernetes manifests (Deployment, Service, Ingress, ConfigMap, Secret), "
            "Dockerfile, and CI/CD pipeline YAML with working config. "
            "All sensitive env vars must go in K8s Secret objects referenced via secretKeyRef — "
            "never in plain env: blocks. No license headers."
        )
    if role == "tech_lead":
        return (
            "Write ARCHITECTURE.md or INTEGRATION.md with technical review, "
            "integration decisions, code standards, and specific code change recommendations."
        )
    return ""






def _plan_code_files(
    role: str,
    agent: AgentConfig,
    ollama_base_url: str,
    user_input: str,
    tech_stack: list[str] | None,
    context_summary: str,
    extra_instruction: str = "",
    tl_tasks: list[dict] | None = None,
) -> list[dict]:
    """Gọi CODING_PLANNER_MODEL để lập kế hoạch danh sách file (L1 — structured output).

    - ChatOllama(format=PLANNER_JSON_SCHEMA): Ollama ép output theo schema {"files": [...]}.
    - Lỗi HẠ TẦNG (kết nối/timeout/5xx) được invoke_llm thử lại với backoff; hết lượt →
      RAISE (không nuốt lỗi) để circuit breaker và trạng thái bước phản ánh đúng sự cố.
    - Output không parse được → thử lại MỘT lần với lời nhắc chỉ trả JSON; vẫn không được
      (hoặc lỗi không phải hạ tầng, ví dụ model chưa pull) → [] (caller fallback single-call).
    - Context: đề bài theo ngân sách PLANNER_INPUT_TOKENS, context_summary theo
      PLANNER_CONTEXT_TOKENS (thay cho user_input[:500] + 2.000 ký tự cũ).
    """
    planner_ctx = min(8192, OLLAMA_NUM_CTX)
    stack_str = ", ".join(tech_stack) if tech_stack else "not specified"
    if tl_tasks:
        tl_tasks_section = (
            "IMPORTANT — Team Lead Task Board: your file list MUST cover all of these tasks:\n"
            + _format_tl_task_lines(tl_tasks)
        )
    else:
        tl_tasks_section = ""
    prompt = _PLAN_PROMPT_TMPL.format(
        role_name=agent.name,
        max_files=_MAX_FILES_PER_ROLE,
        user_input=truncate_to_tokens(user_input, PLANNER_INPUT_TOKENS),
        tech_stack=stack_str,
        context_summary=_compact_context_tokens(context_summary, PLANNER_CONTEXT_TOKENS),
        tl_tasks_section=tl_tasks_section,
        extra=f"Constraint: {extra_instruction}" if extra_instruction else "",
    )
    planner = make_chat(
        CODING_PLANNER_MODEL,
        base_url=ollama_base_url,
        num_ctx=planner_ctx,
        num_predict=num_predict_for(
            "planner", CODING_PLANNER_MODEL, num_ctx=planner_ctx,
            prompt_tokens=estimate_tokens(prompt + PLANNER_RETRY_SUFFIX),
        ),
        format=PLANNER_JSON_SCHEMA,
    )
    for attempt in range(2):
        text = prompt if attempt == 0 else prompt + PLANNER_RETRY_SUFFIX
        try:
            resp = invoke_llm(
                planner, [HumanMessage(content=text)],
                kind="planner", model=CODING_PLANNER_MODEL, num_ctx=planner_ctx, label=role,
            )
        except Exception as exc:
            if is_infra_error(exc):
                raise
            logger.warning("File planning failed for %s: %s", role, exc)
            return []
        if hit_token_cap(resp):
            logger.warning(
                "Planner %s chạm trần PLANNER_NUM_PREDICT cho role=%s — JSON có thể bị cắt cụt.",
                CODING_PLANNER_MODEL, role,
            )
        # Bỏ <think>...</think> (reasoning model) — tránh bắt nhầm JSON nháp.
        files = parse_planner_files(_strip_thinking(str(resp.content)))
        if files is not None:
            return [f for f in files if isinstance(f, dict) and "filename" in f][:_MAX_FILES_PER_ROLE]
        logger.warning("Planner output for %s is not valid JSON (attempt %d/2)", role, attempt + 1)
    return []


def _generate_one_file(
    filename: str,
    description: str,
    language: str,
    agent: AgentConfig,
    ollama_base_url: str,
    tech_stack: list[str] | None,
    extra_instruction: str = "",
    context_snippet: str = "",
    *,
    file_context: str = "",
) -> str:
    """Sinh nội dung một file bằng coding model.

    *file_context*: khối "## File context" riêng của file (P3). *context_snippet* (cũ):
    context rút gọn của review role — chỉ dùng khi không có file_context.

    Trả nội dung file (không fence bọc ngoài). Raise FileGenerationError nếu lời gọi LLM
    lỗi (sau retry) hoặc không còn nội dung dùng được — caller KHÔNG ghi file đó.
    Tín hiệu dừng (hủy / hạn chót / mạch mở) đi xuyên qua (BaseException).
    """
    num_ctx = _get_num_ctx(agent.model)
    reasoning = filegen_reasoning()
    stack_str = ", ".join(tech_stack) if tech_stack else "not specified"
    if not file_context and context_snippet:
        file_context = f"Review context (previous agents):\n{context_snippet}\n"
    prompt = _FILE_GEN_PROMPT_TMPL.format(
        filename=filename,
        description=description,
        language=language,
        tech_stack=stack_str,
        extra=extra_instruction,
        file_context=file_context,
    )
    system = COMMON_AGENT_RULES + "\n\n---\n\n" + agent.system_prompt + FILEGEN_SYSTEM_SUFFIX
    llm = make_chat(
        agent.model,
        base_url=ollama_base_url,
        num_ctx=num_ctx,
        num_predict=num_predict_for(
            "filegen", agent.model, num_ctx=num_ctx, reasoning=reasoning,
            prompt_tokens=estimate_tokens(system) + estimate_tokens(prompt),
        ),
        reasoning=reasoning,
    )
    try:
        resp = invoke_llm(
            llm, [SystemMessage(content=system), HumanMessage(content=prompt)],
            kind="filegen", model=agent.model, num_ctx=num_ctx, label=filename,
        )
    except Exception as exc:
        logger.warning("File gen failed for %s (%s): %s", agent.name, filename, exc)
        raise FileGenerationError(filename, _short_error(exc)) from exc
    _warn_if_capped(resp, agent, f"FILEGEN_NUM_PREDICT ({filename})")
    result = str(resp.content)
    if is_reasoning_model(agent.model):
        result = _strip_thinking(result)
    result = _strip_code_fence(result, language, filename)
    result = _deloop(result, language, filename=filename)
    if not result.strip():
        reason = "model returned no file content"
        if hit_token_cap(resp):
            reason += " (hit FILEGEN_NUM_PREDICT)"
        logger.warning("File gen empty for %s (%s): %s", agent.name, filename, reason)
        raise FileGenerationError(filename, reason)
    return result


def _rag_for_file(rag_api_url: str, question: str, project: str | None, top_k: int) -> str:
    """Truy vấn RAG riêng cho một file (qua _query_rag để test vá được)."""
    return _query_rag(rag_api_url, question, project, top_k)


def _generate_artifacts_multi_turn(
    role: str,
    agent: AgentConfig,
    ollama_base_url: str,
    context: str,
    user_input: str,
    tech_stack: list[str] | None,
    extra_instruction: str = "",
    tl_output: str | None = None,
    *,
    inputs: CodegenInputs | None = None,
) -> str:
    """Sinh toàn bộ artifact cho một coding role theo quy trình 2 pha.

    *tl_output*: output THÔ của TL (board parse từ đây; None → parse *context*).
    *inputs*: output các bước trước + cấu hình RAG để dựng context riêng cho từng file (P3).

    Pha 1 — planner (structured output) với context theo PLANNER_CONTEXT_TOKENS.
    Pha 2 — sinh từng file với khối context riêng (build_file_context); còn TL task chưa
            cover → follow-up pass. Giữa các file kiểm tra hủy / hạn chót (M9): hết hạn
            chót → dừng, file còn lại ghi là "skipped", trả output MỘT PHẦN (nếu chưa sinh
            được file nào thì raise WorkflowDeadlineExceeded).

    Output: "## <agent>" + khối "## Output Summary" (M8) + các "### FILE:" + section lỗi
    (FILE_GEN_ERRORS_HEADER) + "⚠️ Static checks" + Task Completion Checklist. Không file
    nào sinh được → "[LỖI trong {role}] ..." và bước bị đánh dấu thất bại (StepScope.fail).
    """
    run = current_run()
    scope = current_step()
    inputs = inputs or CodegenInputs()
    context_summary = _compact_context_tokens(context, PLANNER_CONTEXT_TOKENS)

    tl_tasks = _extract_tl_tasks(role, tl_output or context)
    if tl_tasks:
        logger.info("Role=%s: found %d TL tasks to cover", role, len(tl_tasks))

    run.check()
    files = _plan_code_files(
        role, agent, ollama_base_url, user_input, tech_stack,
        context_summary, extra_instruction, tl_tasks=tl_tasks or None,
    )

    if not files:
        logger.warning("No files planned for %s, fallback to single call", role)
        task_block = ""
        if tl_tasks:
            task_block = TL_FALLBACK_HDR + _format_tl_task_lines(tl_tasks, bullet="- ")
        fallback_ctx = _compact_context(context, max(1_000, 2_000 - len(task_block))) + task_block
        run.check()
        output = _call_agent(agent, ollama_base_url, fallback_ctx)
        checklist = build_task_checklist(tl_tasks, [], fallback_text=output)
        summary = build_output_summary(
            generated=[], failed={}, checklist=checklist,
            note="Planner returned no file plan — single-call fallback; code blocks are extracted from this report.",
        )
        return summary + "\n" + output + checklist.markdown

    logger.info("Planned %d files for %s: %s", len(files), role, [f.get("filename") for f in files])

    review_compact = None
    if role in _REVIEW_ROLES:
        def review_compact(limit: int) -> str:
            return _compact_context_tokens(context, limit)
    rag_intent = rag_client.role_intent(agent)

    file_parts: list[str] = []
    generated: list[dict] = []
    contents: dict[str, str] = {}
    failed: dict[str, str] = {}
    deadline_hit = False

    def _name(file_info: dict) -> str:
        return str(file_info.get("filename") or "unknown")

    def _generate(file_info: dict, phase: str) -> None:
        filename = _name(file_info)
        if filename in contents:
            logger.info("%s: skip duplicate file %s for role=%s", phase, filename, role)
            return
        description = str(file_info.get("description", ""))
        language = str(file_info.get("language", "text"))
        logger.info("%s file %s for role=%s", phase, filename, role)
        run.check()
        file_context = build_file_context(
            role, agent, file_info, user_input=user_input, tl_tasks=tl_tasks, inputs=inputs,
            rag_fn=_rag_for_file, rag_intent=rag_intent, review_compact=review_compact,
        )
        try:
            file_content = _generate_one_file(
                filename, description, language, agent, ollama_base_url, tech_stack,
                extra_instruction, file_context=file_context,
            )
        except FileGenerationError as exc:
            failed[filename] = exc.reason
            return
        failed.pop(filename, None)
        file_parts.append(_file_section(filename, language, file_content))
        generated.append(file_info)
        contents[filename] = file_content

    def _run_batch(batch: list[dict], phase: str, *, retry_once: bool = False) -> None:
        nonlocal deadline_hit
        attempted: set[str] = set()
        for i, file_info in enumerate(batch):
            if retry_once:
                fname = _name(file_info)
                if fname in attempted:
                    logger.info("Follow-up skip duplicate file %s for role=%s", fname, role)
                    continue
                attempted.add(fname)
            try:
                _generate(file_info, phase)
            except WorkflowDeadlineExceeded:
                if not generated:
                    raise
                deadline_hit = True
                for rest in batch[i:]:
                    if _name(rest) not in contents:
                        failed.setdefault(_name(rest), "skipped — workflow time budget exhausted")
                logger.warning("Role=%s: hết ngân sách thời gian — dừng sinh file, giữ output một phần", role)
                return

    _run_batch(files, "Generating")

    if tl_tasks and not deadline_hit:
        uncovered = find_uncovered_tasks(tl_tasks, generated)
        if uncovered:
            logger.info(
                "Role=%s: %d TL tasks uncovered after initial pass — running follow-up loop",
                role, len(uncovered),
            )
            followup_input = (
                user_input
                + "\n\nFOCUS: The following Team Lead tasks were not yet addressed — "
                "implement them now:\n"
                + "\n".join(f"- {t['task']}" for t in uncovered)
            )
            try:
                run.check()
                followup_files = _plan_code_files(
                    role, agent, ollama_base_url, followup_input, tech_stack,
                    context_summary, extra_instruction, tl_tasks=uncovered,
                )
            except WorkflowDeadlineExceeded:
                if not generated:
                    raise
                deadline_hit, followup_files = True, []
            _run_batch(followup_files, "Follow-up: generating", retry_once=True)

    if not generated:
        logger.error("Role=%s: tất cả %d file lên kế hoạch đều sinh lỗi", role, len(failed))
        if scope is not None:
            scope.fail(f"Không sinh được file nào ({len(failed)} file lên kế hoạch đều thất bại)")
        return (
            f"[LỖI trong {role}] Không sinh được file nào "
            f"({len(failed)} file lên kế hoạch đều thất bại).\n"
            + _file_errors_section(failed)
        )

    if failed:
        logger.warning(
            "Role=%s: %d/%d file sinh lỗi: %s",
            role, len(failed), len(failed) + len(generated), list(failed),
        )

    findings = check_files([
        (_name(f), str(f.get("language", "text")), contents[_name(f)]) for f in generated
    ])
    if scope is not None:
        scope.extra["static_checks"] = [f.as_dict() for f in findings]
        scope.extra["files_generated"] = len(generated)
        scope.extra["files_failed"] = len(failed)
    checklist = build_task_checklist(tl_tasks, generated, contents)
    summary = build_output_summary(
        generated=[_name(f) for f in generated],
        failed=failed,
        checklist=checklist,
        static_findings=len(findings),
        todo_markers=count_todo_markers(list(contents.values())),
        note="Stopped early: workflow time budget exhausted." if deadline_hit else "",
    )
    parts = [f"## {agent.name}\n", summary, *file_parts]
    if failed:
        parts.append(_file_errors_section(failed))
    if findings:
        parts.append(findings_section(findings))
    if checklist.markdown:
        parts.append(checklist.markdown)
    return "\n".join(parts)


def _warn_if_capped(response: object, agent: AgentConfig, cap_name: str) -> None:
    """Ghi log cảnh báo khi Ollama dừng sinh vì chạm trần num_predict (*cap_name*)."""
    if hit_token_cap(response):
        logger.warning(
            "Agent '%s' (model=%s) chạm trần %s — output có thể bị cắt cụt.",
            agent.name, agent.model, cap_name,
        )


def _call_agent(
    agent: AgentConfig,
    ollama_base_url: str,
    context: str,
) -> str:
    """Gọi LLM một lần với system prompt đầy đủ của agent + context đã tổng hợp.

    Output < 30 ký tự → retry với context rút gọn 1.500 ký tự. Retry rỗng mà lần đầu có
    nội dung → trả lần đầu. Cả hai rỗng → EmptyAgentOutputError. Lỗi hạ tầng được
    invoke_llm thử lại (backoff + breaker); num_predict kẹp theo prompt ước lượng (M7).
    """
    num_ctx = _get_num_ctx(agent.model)
    system = COMMON_AGENT_RULES + "\n\n---\n\n" + agent.system_prompt
    sys_tokens = estimate_tokens(system)
    is_reasoning = is_reasoning_model(agent.model)
    sys_msg = SystemMessage(content=system)

    # Một instance cho cả lần gọi chính lẫn retry: trần num_predict tính theo prompt ĐẦY
    # ĐỦ (lớn nhất) nên cũng an toàn cho prompt retry đã rút gọn.
    llm = make_chat(
        agent.model,
        base_url=ollama_base_url,
        num_ctx=num_ctx,
        num_predict=num_predict_for(
            "report", agent.model, num_ctx=num_ctx,
            prompt_tokens=sys_tokens + estimate_tokens(context),
        ),
    )

    def _ask(text: str) -> str:
        response = invoke_llm(
            llm, [sys_msg, HumanMessage(content=text)],
            kind="report", model=agent.model, num_ctx=num_ctx, label=agent.name,
        )
        _warn_if_capped(response, agent, "REPORT_NUM_PREDICT")
        out = str(response.content)
        return _strip_thinking(out) if is_reasoning else out

    result = _ask(context)
    if len(result.strip()) < 30:
        logger.warning(
            "Agent '%s' (model=%s) trả về output rất ngắn (%d chars) — retry với context rút gọn.",
            agent.name, agent.model, len(result.strip()),
        )
        first = result
        result = _ask(_compact_context(context, 1_500))
        if not result.strip() and first.strip():
            result = first

    if not result.strip():
        raise EmptyAgentOutputError(
            f"Model {agent.model} trả về output rỗng sau 2 lần gọi "
            "(có thể chạm trần REPORT_NUM_PREDICT khi đang suy nghĩ, hoặc tràn context)."
        )
    return result


# ── Context builder — shared by _build_node and run_single_step ──────────────────


def _dep_section(
    dep: str, text: str, dep_max_chars: int, failed_roles: frozenset[str], review_sections: bool,
) -> str:
    """Phần "## Output of <dep>" — marker nếu dep thất bại, ngược lại rút gọn theo token."""
    if dep in failed_roles or is_failed_output(text):
        body = unavailable_marker(dep)
    else:
        body = condense_dep_output(
            text, dep_tokens_from_chars(dep_max_chars), include_review_sections=review_sections,
        )
    return f"{CTX_DEP_HDR_PREFIX}{AGENTS[dep].name}\n{body}"


def _build_context_parts(
    role: str,
    agent: AgentConfig,
    user_input: str,
    step_outputs: dict[str, str],
    tech_stack: list[str] | None,
    dep_max_chars: int,
    rag_enabled: bool = False,
    rag_api_url: str = "",
    project: str | None = None,
    rag_top_k: int = RAG_TOP_K,
    extra_context: str | None = None,
    failed_roles: frozenset[str] | set[str] | None = None,
) -> list[str]:
    """Lắp ráp context-parts cho mọi lần gọi agent (node workflow và run_single_step).

    Tiêu đề section bằng tiếng Anh (quy tắc 11). Output phụ thuộc được rút gọn theo token
    (dep_max_chars quy đổi qua bộ ước lượng chung); bước phụ thuộc thất bại → marker
    "[UNAVAILABLE: <role> failed]". RAG: truy vấn ngắn theo role (rag_client.build_queries).
    """
    failed = frozenset(failed_roles or ())
    parts: list[str] = [f"{CTX_INPUT_HDR}{user_input}"]

    if role in _DATE_HINT_ROLES:
        now = datetime.now()
        parts.append(DATE_HINT_TMPL.format(date=now.strftime("%Y-%m-%d"), month=now.month, year=now.year))

    if tech_stack:
        parts.append(STACK_HINT_TMPL.format(stack_lines="\n".join(f"- {item}" for item in tech_stack)))

    review_sections = role in _REVIEW_SECTION_ROLES
    for dep in agent.depends_on:
        if dep in step_outputs:
            parts.append(_dep_section(dep, step_outputs[dep], dep_max_chars, failed, review_sections))

    if extra_context:
        parts.append(f"{CTX_EXTRA_HDR}{extra_context}")

    if rag_enabled and rag_api_url:
        usable = {r: t for r, t in step_outputs.items() if r not in failed and not is_failed_output(t)}
        queries = rag_client.build_queries(agent, user_input, usable)
        rag_text = rag_client.retrieve_for_queries(
            rag_api_url, queries, project, rag_top_k,
            query_fn=lambda url, q, proj, k: _query_rag(url, q, proj, k),
        )
        if rag_text:
            parts.append(f"{CTX_RAG_HDR}{truncate_to_tokens(rag_text, RAG_CONTEXT_TOKENS)}")

    if role in _DB_HINT_ROLES and tech_stack:
        hint = DB_HINTS.get((role, _detect_db_type(tech_stack)))
        if hint:
            parts.append(hint)

    return parts


# ── Thực thi một bước → StepResult (dùng chung node + run_single_step) ──────────────

_ERROR_PREFIX_TMPL = "[LỖI trong {role}]"


def _failed_roles_from(step_outputs: dict[str, str], step_meta: dict[str, dict] | None) -> frozenset[str]:
    """Role đã thất bại: step_meta[role]["ok"] is False, hoặc output lỗi kiểu cũ."""
    failed = {r for r, m in (step_meta or {}).items() if isinstance(m, dict) and m.get("ok") is False}
    failed |= {r for r, t in step_outputs.items() if is_failed_output(t)}
    return frozenset(failed)


def _execute_step(
    role: str,
    *,
    user_input: str,
    step_outputs: dict[str, str],
    failed_roles: frozenset[str],
    tech_stack: list[str] | None,
    rag_enabled: bool,
    rag_api_url: str,
    project: str | None,
    rag_top_k: int,
    ollama_base_url: str,
    extra_context: str | None = None,
    catch_errors: bool = True,
) -> StepResult:
    """Chạy một bước, trả StepResult. Tín hiệu dừng (WorkflowInterrupted) luôn đi xuyên qua.

    catch_errors=False (run_single_step kiểu cũ): Exception được raise lại cho caller.
    """
    agent = AGENTS[role]
    dep_max_chars = _PER_DEP_CHARS.get(role, MAX_PREV_OUTPUT_CHARS)
    prefix = _ERROR_PREFIX_TMPL.format(role=role)
    with step_scope(role, agent.model) as scope:
        error: str | None = None
        try:
            current_run().check()
            context = "\n".join(_build_context_parts(
                role=role,
                agent=agent,
                user_input=user_input,
                step_outputs=step_outputs,
                tech_stack=tech_stack,
                dep_max_chars=dep_max_chars,
                rag_enabled=rag_enabled,
                rag_api_url=rag_api_url,
                project=project,
                rag_top_k=rag_top_k,
                extra_context=extra_context,
                failed_roles=failed_roles,
            ))
            if role in _ARTIFACT_ROLES:
                tl_raw = step_outputs.get("tl")
                if "tl" in failed_roles or (tl_raw and is_failed_output(tl_raw)):
                    tl_raw = None
                output = _generate_artifacts_multi_turn(
                    role, agent, ollama_base_url, context, user_input, tech_stack,
                    _compute_extra_instruction(role, tech_stack),
                    tl_output=tl_raw,
                    inputs=CodegenInputs(
                        step_outputs=step_outputs, failed_roles=failed_roles,
                        rag_enabled=rag_enabled, rag_api_url=rag_api_url, project=project,
                    ),
                )
            else:
                output = _call_agent(agent, ollama_base_url, context)
            if scope.failed:
                error = scope.error or "step failed"
            elif output.startswith(prefix):
                error = output.splitlines()[0][len(prefix):].strip() or "step failed"
        except WorkflowInterrupted:
            agent_metrics.observe_step(role, scope.metrics()["duration_s"], False)
            raise
        except Exception as exc:
            agent_metrics.observe_step(role, scope.metrics()["duration_s"], False)
            if not catch_errors:
                raise
            logger.error("Agent '%s' gặp lỗi: %s", role, exc)
            output = f"{prefix} {exc}"
            error = str(exc) or type(exc).__name__
            return StepResult(
                role, False, output, error, scope.metrics(),
                {**scope.extra, "exception": type(exc).__name__},
            )
        metrics = scope.metrics()
        agent_metrics.observe_step(role, metrics["duration_s"], error is None)
        return StepResult(role, error is None, output, error, metrics, dict(scope.extra))


# ── Factory tạo node ───────────────────────────────────────────────────────────────

def _build_node(role: str):
    """Factory tạo LangGraph node cho một role SDLC (closure giữ AgentConfig)."""
    agent = AGENTS[role]

    def node_fn(state: SDLCState) -> dict:
        step_outputs: dict[str, str] = state.get("step_outputs", {}) or {}
        # Resume (M10): bước đã hoàn thành trước restart → dùng lại output đã lưu.
        if role in (state.get("skip_roles") or []) and role in step_outputs:
            logger.info("Step %d | %s | resumed — dùng lại output đã lưu", agent.step_id, agent.name)
            return {
                "step_outputs": {role: step_outputs[role]},
                "completed_steps": [role],
                "step_meta": {role: {"ok": True, "error": None, "metrics": {}, "resumed": True}},
            }
        logger.info("Step %d | %s | model=%s", agent.step_id, agent.name, agent.model)
        with use_run(get_run(state.get("run_id"))):
            result = _execute_step(
                role,
                user_input=state["user_input"],
                step_outputs=step_outputs,
                failed_roles=_failed_roles_from(step_outputs, state.get("step_meta")),
                tech_stack=state.get("tech_stack"),
                rag_enabled=state.get("rag_enabled", False),
                rag_api_url=state.get("rag_api_url", ""),
                project=state.get("project"),
                rag_top_k=state.get("rag_top_k", RAG_TOP_K),
                ollama_base_url=state.get("ollama_base_url", OLLAMA_BASE_URL),
            )
        logger.info("Step %d | %s | ok=%s output_len=%d",
                    agent.step_id, agent.name, result.ok, len(result.output))
        update: dict = {
            "step_outputs": {role: result.output},
            "completed_steps": [role],
            "step_meta": {role: result.meta()},
        }
        if not result.ok:
            update["error"] = f"Bước '{role}' thất bại: {result.error}"
        return update

    node_fn.__name__ = f"{role}_node"
    return node_fn

# ── Xây dựng đồ thị ───────────────────────────────────────────────────────────────

def build_workflow():
    """Biên dịch và trả về SDLC LangGraph StateGraph.

    Thêm node theo thứ tự WORKFLOW_STEPS, thêm cạnh tuần tự giữa các node
    liên tiếp để đảm bảo luồng SDLC từ BA đến Clarifier luôn chạy đúng thứ tự.

    Trả về:
        CompiledGraph: LangGraph runnable đã compile, sẵn sàng để stream() hoặc invoke().
    """
    graph: StateGraph = StateGraph(SDLCState)

    for role in WORKFLOW_STEPS:
        graph.add_node(role, _build_node(role))

    graph.set_entry_point(WORKFLOW_STEPS[0])

    for i in range(len(WORKFLOW_STEPS) - 1):
        graph.add_edge(WORKFLOW_STEPS[i], WORKFLOW_STEPS[i + 1])

    graph.add_edge(WORKFLOW_STEPS[-1], END)

    return graph.compile()


# ── Singleton workflow — chỉ compile một lần, cache module-level ────────────────
# Double-checked locking: kiểm tra _workflow trước lock (fast path), kiểm tra lại
# sau lock (safe path). Đảm bảo StateGraph chỉ được compile đúng một lần dù
# nhiều HTTP request đến đồng thời lúc container vừa khởi động.

_workflow = None
_workflow_lock = threading.Lock()


def get_workflow():
    global _workflow
    if _workflow is None:
        with _workflow_lock:
            if _workflow is None:  # kiểm tra lại bên trong lock
                _workflow = build_workflow()
    return _workflow


# ── Chạy từng bước đơn lẻ (endpoint /agent/{role} + Clarifier regen) ─────────────

def run_single_step(
    role: str,
    user_input: str,
    project: str | None = None,
    extra_context: str | None = None,
    prev_outputs: dict[str, str] | None = None,
    tech_stack: list[str] | None = None,
    rag_enabled: bool = True,
    rag_top_k: int = RAG_TOP_K,
    ollama_base_url: str = OLLAMA_BASE_URL,
    rag_api_url: str = RAG_API_URL,
    failed_roles: frozenset[str] | set[str] | None = None,
    return_result: bool = False,
) -> Any:
    """Chạy một agent đơn lẻ với context giống hệt node workflow.

    return_result=False (mặc định, tương thích cũ): trả chuỗi output; Exception được raise.
    return_result=True: trả StepResult (ok/output/error/metrics) — lỗi không raise.
    Tín hiệu dừng (hủy / hạn chót / mạch mở) luôn được raise. Chạy trong RunContext hiện
    tại (resilience.use_run) nếu caller đã đặt.
    """
    if role not in AGENTS:
        raise ValueError(
            f"Unknown role '{role}'. Valid roles: {list(AGENTS.keys())}")
    step_outputs: dict[str, str] = prev_outputs or {}
    failed = frozenset(failed_roles or ()) | _failed_roles_from(step_outputs, None)
    result = _execute_step(
        role,
        user_input=user_input,
        step_outputs=step_outputs,
        failed_roles=failed,
        tech_stack=tech_stack,
        rag_enabled=rag_enabled,
        rag_api_url=rag_api_url,
        project=project,
        rag_top_k=rag_top_k,
        ollama_base_url=ollama_base_url,
        extra_context=extra_context,
        catch_errors=return_result,
    )
    return result if return_result else result.output
