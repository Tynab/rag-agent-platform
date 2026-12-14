"""L1 + L2 + L10 — planner structured output, JSON-first cho TL board / Clarifier §10."""

import re
from types import SimpleNamespace

import pytest

parsers = pytest.importorskip("parsers")
prompts = pytest.importorskip("prompts")
workflow = pytest.importorskip("workflow")
resilience = pytest.importorskip("resilience")
agents = pytest.importorskip("agents")


# ── L10: tách module, re-export giữ import cũ ──────────────────────────────────


def test_reexports_keep_old_imports_working():
    assert workflow._extract_tl_tasks is parsers._extract_tl_tasks
    assert workflow._parse_clarifier_regen_list is parsers._parse_clarifier_regen_list
    assert workflow._FILE_GEN_PROMPT_TMPL is prompts._FILE_GEN_PROMPT_TMPL
    assert "{file_context}" in prompts._FILE_GEN_PROMPT_TMPL


def test_context_headers_are_english():
    hdrs = (prompts.CTX_INPUT_HDR, prompts.CTX_DATE_HDR, prompts.CTX_STACK_HDR, *prompts.CTX_BODY_HDRS,
            prompts.FILE_CTX_HDR, prompts.TL_FALLBACK_HDR)
    for hdr in hdrs:
        assert not re.search(r"[À-ỹĐđ]", hdr), hdr       # không còn tiếng Việt (rule 11)


# ── Planner (L1) ────────────────────────────────────────────────────────────────


def test_parse_planner_files_object_array_and_garbage():
    obj = '{"files": [{"filename": "a.ts", "description": "x", "language": "ts"}]}'
    assert parsers.parse_planner_files(obj)[0]["filename"] == "a.ts"
    assert parsers.parse_planner_files('[{"filename": "b.ts"}]')[0]["filename"] == "b.ts"
    assert parsers.parse_planner_files('{"files": []}') == []
    assert parsers.parse_planner_files("no json here") is None


class _Planner:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.kwargs = None

    def make_chat(self, *a, **kw):
        self.kwargs = kw
        return self

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return SimpleNamespace(content=r, response_metadata={})


def _plan(monkeypatch, replies):
    fake = _Planner(replies)
    monkeypatch.setattr(workflow, "make_chat", fake.make_chat)
    monkeypatch.setattr(resilience, "LLM_RETRY_BASE_SECONDS", 0)
    with resilience.use_run(resilience.RunContext("r", breaker=resilience.CircuitBreaker(threshold=99))):
        files = workflow._plan_code_files("be", workflow.AGENTS["be"], "http://x", "Build", ["nestjs"], "ctx")
    return files, fake


def test_planner_uses_json_schema_format(monkeypatch):
    files, fake = _plan(monkeypatch, ['{"files": [{"filename": "src/a.ts", "description": "a", "language": "ts"}]}'])
    assert [f["filename"] for f in files] == ["src/a.ts"]
    assert fake.kwargs["format"] == prompts.PLANNER_JSON_SCHEMA
    assert prompts.PLANNER_JSON_SCHEMA["properties"]["files"]["type"] == "array"


def test_planner_retries_once_on_parse_failure_then_falls_back(monkeypatch):
    files, fake = _plan(monkeypatch, ["oops", '{"files": [{"filename": "x.ts"}]}'])
    assert [f["filename"] for f in files] == ["x.ts"] and len(fake.prompts) == 2
    assert fake.prompts[1].endswith(prompts.PLANNER_RETRY_SUFFIX)
    files, fake = _plan(monkeypatch, ["oops", "still oops"])
    assert files == [] and len(fake.prompts) == 2


def test_planner_raises_on_infrastructure_errors(monkeypatch):
    with pytest.raises(ConnectionError):
        _plan(monkeypatch, [ConnectionError("down")] * 10)


def test_planner_non_infra_error_falls_back(monkeypatch):
    files, _ = _plan(monkeypatch, [ValueError("model not found")])
    assert files == []


# ── L2: TL board JSON trước, regex sau ──────────────────────────────────────────

TL_JSON = """## 6. BE Task Board
| Task ID | Task | Priority |
|---|---|---|
| BE-09 | Table only task | P2 |

## 11. Machine-readable task boards
```json
{"task_boards": {"be": [{"id": "BE-01", "task": "Implement login API", "priority": "P0"},
                        {"id": "BE-02", "task": "Orders CRUD", "priority": "p1"}],
                 "fe": []}}
```
"""


def test_tl_board_json_block_is_preferred():
    tasks = parsers._extract_tl_tasks("be", TL_JSON)
    assert [(t["id"], t["task"], t["priority"]) for t in tasks] == [
        ("BE-01", "Implement login API", "P0"), ("BE-02", "Orders CRUD", "P1"),
    ]


def test_tl_board_falls_back_to_table_when_json_missing_or_empty():
    no_json = TL_JSON.split("## 11.")[0]
    assert [t["id"] for t in parsers._extract_tl_tasks("be", no_json)] == ["BE-09"]
    # Board JSON rỗng cho fe → fallback regex (không có bảng fe → []).
    assert parsers._extract_tl_tasks("fe", TL_JSON) == []


def test_tl_prompt_asks_for_json_block():
    assert "task_boards" in agents.AGENTS["tl"].system_prompt


# ── L2: Clarifier §10 JSON trước, regex sau ─────────────────────────────────────

CLARIFIER = """## 10. Regeneration Recommendations
Backend should be regenerated because of missing endpoints.
```json
{"regenerate": [{"role": "dba", "reason": "schema missing orders"}, {"role": "Tech Lead", "reason": "x"},
                {"role": "ba", "reason": "not eligible"}]}
```
"""


def test_clarifier_json_block_is_preferred_over_prose():
    roles = parsers._parse_clarifier_regen_list(CLARIFIER)
    assert set(roles) == {"dba", "tech_lead"}           # prose "Backend" bị bỏ qua, ba không đủ điều kiện


def test_clarifier_empty_json_means_no_regen():
    text = "## 10. Regeneration Recommendations\nAll good.\n```json\n{\"regenerate\": []}\n```\n"
    assert parsers._parse_clarifier_regen_list(text) == []


def test_clarifier_regex_fallback_still_works():
    text = "## 10. Regeneration Recommendations\n- **BE**: regenerate — missing endpoints\n"
    assert parsers._parse_clarifier_regen_list(text) == ["be"]


def test_clarifier_prompt_asks_for_json_block():
    assert '"regenerate"' in agents.AGENTS["clarifier"].system_prompt


def test_extract_json_blocks_skips_invalid():
    text = "```json\n{bad}\n```\n```json\n{\"a\": 1}\n```\n```python\n{\"b\": 2}\n```"
    assert parsers.extract_json_blocks(text) == [{"a": 1}]
