"""P3/H3 + M8 + M13 — context từng file, rút gọn output phụ thuộc, truy vấn RAG theo role."""

import pytest

codegen_context = pytest.importorskip("codegen_context")
rag_client = pytest.importorskip("rag_client")
token_budget = pytest.importorskip("token_budget")
task_tracking = pytest.importorskip("task_tracking")
workflow = pytest.importorskip("workflow")

SA_OUTPUT = """## API Contracts
| Method | Path | Description |
|---|---|---|
| POST | /api/auth/login | Login with email + password, returns JWT |
| GET | /api/orders | List orders of current user |
| DELETE | /api/products/{id} | Remove a product |

## Deployment
Kubernetes with 3 replicas behind nginx ingress.
""" + "\n".join(f"Unrelated paragraph {i} about monitoring dashboards and grafana." for i in range(60))

DBA_OUTPUT = """## Schema
| Table | Columns |
|---|---|
| users | id, email, password_hash, created_at |
| orders | id, user_id, total, status |
| audit_logs | id, actor, action |
"""

TL_TASKS = [
    {"id": "BE-01", "task": "Implement POST /api/auth/login", "priority": "P0"},
    {"id": "BE-02", "task": "Implement GET /api/orders listing", "priority": "P1"},
    {"id": "BE-03", "task": "Grafana dashboards", "priority": "P2"},
]

LOGIN = {"filename": "src/auth/login.controller.ts", "description": "auth login endpoint: check users email and password, return JWT", "language": "ts"}


def _ctx(budget=1500, rag_fn=None, failed=frozenset(), **kw):
    inputs = codegen_context.CodegenInputs(
        step_outputs={"sa": SA_OUTPUT, "dba": DBA_OUTPUT, "ba": "BA doc"},
        failed_roles=failed, rag_enabled=rag_fn is not None, rag_api_url="http://rag", project="crm",
    )
    return codegen_context.build_file_context(
        "be", workflow.AGENTS["be"], LOGIN, user_input="Build an order management CRM " * 20,
        tl_tasks=TL_TASKS, inputs=inputs, budget_tokens=budget, rag_fn=rag_fn,
        rag_intent="backend API", **kw,
    )


def test_file_context_selects_relevant_contract_rows_and_tasks():
    ctx = _ctx()
    assert ctx.startswith("## File context")
    assert "### Project goal (condensed)" in ctx
    assert "/api/auth/login" in ctx                      # SA endpoint liên quan
    assert "users" in ctx                                # DBA entity liên quan (login → users)
    assert "BE-01" in ctx and "BE-03" not in ctx         # chỉ task file này cover
    assert "/api/products" not in ctx                    # endpoint không liên quan bị lọc
    assert "grafana dashboards." not in ctx.lower()


def test_file_context_respects_token_budget():
    for budget in (300, 800, 3000):
        ctx = _ctx(budget=budget)
        assert token_budget.estimate_tokens(ctx) <= budget * 1.1 + 20


def test_file_context_uses_short_rag_query_per_file():
    calls = []

    def rag_fn(url, question, project, top_k):
        calls.append((url, question, project, top_k))
        return "[SOURCE 1] auth.md\nUse bcrypt for password hashing."

    ctx = _ctx(rag_fn=rag_fn)
    assert len(calls) == 1
    url, question, project, top_k = calls[0]
    assert url == "http://rag" and project == "crm"
    assert top_k == codegen_context.FILEGEN_RAG_TOP_K
    assert "login.controller.ts" in question and "backend API" in question
    assert token_budget.estimate_tokens(question) < 120           # truy vấn NGẮN
    assert "bcrypt" in ctx


def test_failed_upstream_is_marker_not_content():
    ctx = _ctx(failed=frozenset({"sa"}))
    assert "/api/auth/login" not in ctx.split("### Relevant")[0] or "[UNAVAILABLE: sa failed]" in ctx
    assert "[UNAVAILABLE: sa failed]" in ctx


def test_select_relevant_scores_by_identifier_overlap():
    out = codegen_context.select_relevant(
        [("SA", SA_OUTPUT)], codegen_context._identifier_terms("orders list endpoint"), 200,
    )
    assert "/api/orders" in out and "/api/products" not in out


# ── M8: rút gọn output phụ thuộc = summary + head (+ tail) ─────────────────────


def _coding_output():
    summary = task_tracking.build_output_summary(
        generated=["src/a.ts", "src/b.ts"], failed={"src/c.ts": "ReadTimeout"},
        checklist=None, static_findings=[], todo_markers=0, note=None,
    )
    body = "\n".join(f"line {i} " + "x" * 80 for i in range(400))
    errors = workflow.FILE_GEN_ERRORS_HEADER + "- `src/c.ts` — ReadTimeout\n"
    checklist = "\n## ✅ Task Completion Checklist (TL Task Board → Implementation)\n| BE-01 | x | P0 | ❌ Missing | — |\n"
    return "## Backend\n" + summary + "\n" + body + "\nTAIL-END\n" + errors + checklist


def test_output_summary_block_lists_files_and_errors():
    out = _coding_output()
    assert task_tracking.SUMMARY_HEADER in out
    summary = out[out.index(task_tracking.SUMMARY_HEADER):out.index("line 0")]
    assert "src/a.ts" in summary and "src/c.ts" in summary


def test_condense_keeps_summary_head_and_tail():
    out = _coding_output()
    short = codegen_context.condense_dep_output(out, 600)
    assert token_budget.estimate_tokens(short) <= 700
    assert task_tracking.SUMMARY_HEADER in short
    assert "line 0" in short                                 # head
    assert "Task Completion Checklist" in short or "TAIL" in short or "Missing" in short  # tail


def test_condense_for_review_roles_pins_error_and_checklist_sections():
    out = _coding_output()
    short = codegen_context.condense_dep_output(out, 600, include_review_sections=True)
    assert "File generation errors" in short
    assert "Task Completion Checklist" in short and "❌ Missing" in short


def test_clarifier_context_sees_file_errors_and_checklist():
    agent = workflow.AGENTS["clarifier"]
    deps = {d: _coding_output() for d in agent.depends_on}
    parts = workflow._build_context_parts(
        "clarifier", agent, "Build", deps, None, 1500, rag_enabled=False,
    )
    ctx = "".join(parts)
    assert "File generation errors" in ctx and "Task Completion Checklist" in ctx


def test_planner_context_is_token_budgeted(monkeypatch):
    seen = {}

    def fake_invoke(chat, messages, **kw):
        seen["prompt"] = messages[-1].content
        from types import SimpleNamespace
        return SimpleNamespace(content='{"files": []}', response_metadata={})

    monkeypatch.setattr(workflow, "invoke_llm", fake_invoke)
    monkeypatch.setattr(workflow, "make_chat", lambda *a, **k: object())
    big_input = "Requirement sentence about orders and users. " * 400
    big_ctx = "## Output of SA\n" + SA_OUTPUT * 5
    workflow._plan_code_files("be", workflow.AGENTS["be"], "http://x", big_input, ["nestjs"], big_ctx)
    prompt = seen["prompt"]
    # Lớn hơn giới hạn cũ (500 + 2000 ký tự) nhưng vẫn nằm trong ngân sách token.
    assert len(prompt) > 2500
    assert token_budget.estimate_tokens(prompt) <= workflow.PLANNER_CONTEXT_TOKENS + workflow.PLANNER_INPUT_TOKENS + 800


# ── M13: truy vấn RAG theo role ─────────────────────────────────────────────────


def test_build_queries_are_short_and_include_upstream_entities():
    agent = workflow.AGENTS["be"]
    queries = rag_client.build_queries(agent, "Xây CRM quản lý đơn hàng " * 500, {"sa": SA_OUTPUT})
    assert len(queries) == 2
    assert all(token_budget.estimate_tokens(q) < 200 for q in queries)
    assert queries[0].startswith(rag_client.role_intent(agent))
    assert "/api/auth/login" in queries[1]


def test_merge_contexts_dedupes_and_caps():
    a = "[SOURCE 1] a.md\nalpha\n\n---\n\n[SOURCE 2] b.md\nbeta"
    b = "[SOURCE 1] b.md\nbeta\n\n---\n\n[SOURCE 2] c.md\ngamma"
    merged = rag_client.merge_contexts([a, b], top_k=3)
    assert merged.count("beta") == 1 and "alpha" in merged and "gamma" in merged
    assert rag_client.merge_contexts([a, b], top_k=1).count("---") == 0


def test_query_rag_uses_retrieve_timeout_and_bearer_token(monkeypatch):
    seen = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"context": "ctx"}

    def fake_post(url, json=None, timeout=None, headers=None):
        seen.update(url=url, json=json, timeout=timeout, headers=headers)
        return _Resp()

    monkeypatch.setattr(rag_client.requests, "post", fake_post)
    monkeypatch.setattr(rag_client, "RAG_RETRIEVE_TIMEOUT", 30.0)
    monkeypatch.setattr(rag_client, "RAG_API_TOKEN", "s3cret")
    assert rag_client.query_rag("http://rag", "q", "crm", 3) == "ctx"
    assert seen["url"] == "http://rag/retrieve" and seen["timeout"] == 30.0
    assert seen["headers"] == {"Authorization": "Bearer s3cret"}
    monkeypatch.setattr(rag_client, "RAG_API_TOKEN", "")
    rag_client.query_rag("http://rag", "q", None, 3)
    assert seen["headers"] is None


def test_retrieve_timeout_env_fallback(monkeypatch):
    monkeypatch.delenv("RAG_RETRIEVE_TIMEOUT", raising=False)
    monkeypatch.setenv("RAG_TIMEOUT", "45")
    assert rag_client._retrieve_timeout_from_env() == 45.0
    monkeypatch.setenv("RAG_RETRIEVE_TIMEOUT", "12")
    assert rag_client._retrieve_timeout_from_env() == 12.0
    monkeypatch.delenv("RAG_RETRIEVE_TIMEOUT")
    monkeypatch.delenv("RAG_TIMEOUT")
    assert rag_client._retrieve_timeout_from_env() == 30.0
