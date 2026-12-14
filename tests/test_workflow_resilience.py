"""P4/H4 + M7 + M9 — retry/backoff, circuit breaker, StepResult, num_predict, hủy/hạn chót.

Không gọi Ollama: lời gọi LLM là hàm giả; ChatOllama được thay bằng fake.
"""

import dataclasses
import logging
import threading
import time
from types import SimpleNamespace

import pytest

resilience = pytest.importorskip("resilience")
token_budget = pytest.importorskip("token_budget")
llm = pytest.importorskip("llm")
workflow = pytest.importorskip("workflow")


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(resilience, "LLM_RETRY_BASE_SECONDS", 0)


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


# ── token_budget: một bộ ước lượng dùng chung ──────────────────────────────────


def test_estimate_tokens_latin_and_vietnamese():
    assert token_budget.estimate_tokens("") == 0
    assert token_budget.estimate_tokens("a" * 35) == 10            # 3.5 ký tự / token
    # Ký tự ngoài ASCII (tiếng Việt có dấu) đắt hơn → ước lượng cao hơn cùng độ dài.
    assert token_budget.estimate_tokens("ệ" * 35) > token_budget.estimate_tokens("e" * 35)


def test_truncate_to_tokens_respects_budget():
    text = "word " * 2000
    cut = token_budget.truncate_to_tokens(text, 100)
    assert token_budget.estimate_tokens(cut) <= 100
    assert text.startswith(cut.rstrip()[:50])


def test_head_tail_keeps_both_ends_with_marker():
    text = "HEAD " + "x" * 5000 + " TAIL"
    out = token_budget.head_tail(text, 200)
    assert out.startswith("HEAD") and out.rstrip().endswith("TAIL")
    assert "omitted" in out
    assert token_budget.estimate_tokens(out) <= 200 + token_budget.estimate_tokens(token_budget.OMISSION_MARKER)
    assert token_budget.head_tail("short", 200) == "short"


# ── is_infra_error / backoff ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "exc, infra",
    [
        (ConnectionError("refused"), True),
        (TimeoutError("slow"), True),
        (_HTTPError(503), True),
        (_HTTPError(500), True),
        (_HTTPError(404), False),
        (ValueError("bad json"), False),
    ],
)
def test_is_infra_error(exc, infra):
    assert resilience.is_infra_error(exc) is infra


def test_backoff_delay_grows_exponentially_with_jitter():
    for attempt in range(4):
        d = resilience.backoff_delay(attempt, base=2.0)
        raw = 2.0 * 2 ** attempt
        assert 0.5 * raw <= d <= 1.5 * raw
    assert resilience.backoff_delay(3, base=0) == 0.0
    assert resilience.backoff_delay(30, base=2.0) <= 1.5 * resilience._RETRY_MAX_SLEEP_SECONDS


# ── call_with_retry + breaker ───────────────────────────────────────────────────


def _flaky(fail_times, exc_factory=lambda: ConnectionError("down")):
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= fail_times:
            raise exc_factory()
        return "ok"

    return fn, calls


def test_retry_recovers_from_transient_infra_errors():
    fn, calls = _flaky(2)
    with resilience.use_run(resilience.RunContext("r")), resilience.step_scope("be", "m") as scope:
        assert resilience.call_with_retry(fn, what="t", max_retries=3) == "ok"
    assert len(calls) == 3
    assert scope.retries == 2 and scope.llm_errors == 2


def test_retry_gives_up_after_max_retries_and_reraises():
    fn, calls = _flaky(10)
    ctx = resilience.RunContext("r", breaker=resilience.CircuitBreaker(threshold=5))
    with resilience.use_run(ctx), pytest.raises(ConnectionError):
        resilience.call_with_retry(fn, what="t", max_retries=2)
    assert len(calls) == 3


def test_non_infra_error_is_not_retried():
    fn, calls = _flaky(1, lambda: ValueError("parse"))
    with resilience.use_run(resilience.RunContext("r")), pytest.raises(ValueError):
        resilience.call_with_retry(fn, what="t", max_retries=3)
    assert len(calls) == 1


def test_breaker_opens_after_consecutive_infra_failures():
    ctx = resilience.RunContext("r", breaker=resilience.CircuitBreaker(threshold=2))
    fn, _ = _flaky(100)
    with resilience.use_run(ctx):
        with pytest.raises(ConnectionError):
            resilience.call_with_retry(fn, what="a", max_retries=0)
        with pytest.raises(resilience.CircuitOpenError):
            resilience.call_with_retry(fn, what="b", max_retries=0)
        # Mạch đã mở → lời gọi sau dừng NGAY ở run.check() (không gọi fn).
        fn2, calls2 = _flaky(0)
        with pytest.raises(resilience.CircuitOpenError):
            resilience.call_with_retry(fn2, what="c")
        assert calls2 == []


def test_breaker_resets_on_success():
    breaker = resilience.CircuitBreaker(threshold=2)
    assert breaker.record_failure(ConnectionError()) is False
    breaker.record_success()
    assert breaker.record_failure(ConnectionError()) is False
    assert not breaker.is_open


def test_signals_are_not_swallowed_by_except_exception():
    assert not issubclass(resilience.WorkflowCancelled, Exception)
    assert not issubclass(resilience.CircuitOpenError, Exception)


# ── RunContext: hủy / hạn chót ──────────────────────────────────────────────────


def test_run_context_check_cancel_and_deadline():
    ctx = resilience.RunContext("r")
    ctx.check()
    ctx.cancel_event.set()
    with pytest.raises(resilience.WorkflowCancelled):
        ctx.check()
    late = resilience.RunContext("r2", deadline=time.monotonic() - 1, max_seconds=5)
    with pytest.raises(resilience.WorkflowDeadlineExceeded):
        late.check()
    assert resilience.RunContext.with_budget("r3", 0).deadline is None     # 0 = không giới hạn


def test_run_context_sleep_wakes_on_cancel():
    ctx = resilience.RunContext("r")
    threading.Timer(0.05, ctx.cancel_event.set).start()
    started = time.monotonic()
    with pytest.raises(resilience.WorkflowCancelled):
        ctx.sleep(10)
    assert time.monotonic() - started < 5


def test_run_registry_lookup():
    ctx = resilience.RunContext("abc")
    resilience.register_run(ctx)
    try:
        assert resilience.get_run("abc") is ctx
    finally:
        resilience.unregister_run("abc")
    assert resilience.get_run("abc") is None


# ── StepResult / marker ─────────────────────────────────────────────────────────


def test_step_result_meta_and_unavailable_marker():
    r = resilience.StepResult("be", False, "[LỖI trong be] x", "boom", {"duration_s": 1.0}, {"files_failed": 1})
    assert r.meta() == {"ok": False, "error": "boom", "metrics": {"duration_s": 1.0}, "files_failed": 1}
    assert resilience.unavailable_marker("sa") == "[UNAVAILABLE: sa failed]"


def test_failed_dependency_is_replaced_by_unavailable_marker():
    agent = workflow.AGENTS["be"]
    outputs = {"sa": "[LỖI trong sa] Ollama down", "dba": "DBA schema users(id, email)"}
    parts = workflow._build_context_parts(
        "be", agent, "Build CRM", outputs, None, 4000, rag_enabled=False, failed_roles={"sa"},
    )
    ctx = "".join(parts)
    assert "[UNAVAILABLE: sa failed]" in ctx
    assert "Ollama down" not in ctx                        # lỗi không thành "nội dung" cho downstream
    assert "DBA schema users" in ctx
    assert "## Business Goal / Input Requirements" in ctx   # L10: header tiếng Anh


# ── M7: num_predict theo cửa sổ context ────────────────────────────────────────


def test_num_predict_clamped_by_remaining_context(monkeypatch):
    monkeypatch.setattr(llm, "REPORT_NUM_PREDICT", 16384)
    cap = llm.num_predict_for("report", "llama3.1:8b", num_ctx=8192, reasoning=False, prompt_tokens=6000)
    assert cap == 8192 - 6000 - llm.NUM_PREDICT_MARGIN_TOKENS
    # Prompt gần đầy cửa sổ → sàn MIN_NUM_PREDICT (không âm / 0).
    floor = llm.num_predict_for("report", "llama3.1:8b", num_ctx=8192, reasoning=False, prompt_tokens=8100)
    assert floor == llm.MIN_NUM_PREDICT
    # Không biết prompt → giữ hành vi cũ (kẹp num_ctx).
    assert llm.num_predict_for("report", "llama3.1:8b", num_ctx=8192, reasoning=False) == 8192


def test_invoke_llm_records_usage_and_warns_near_window(caplog):
    resp = SimpleNamespace(content="x", response_metadata={"prompt_eval_count": 7000, "eval_count": 900})
    chat = SimpleNamespace(invoke=lambda messages: resp)
    with resilience.use_run(resilience.RunContext("r")), resilience.step_scope("be", "m") as scope:
        with caplog.at_level(logging.INFO, logger=llm.logger.name):
            assert llm.invoke_llm(chat, [], kind="report", model="m", num_ctx=8192) is resp
    assert scope.prompt_eval_count == 7000 and scope.eval_count == 900
    assert scope.near_context_limit is True
    assert "prompt_eval_count=7000" in caplog.text
    assert any(r.levelno == logging.WARNING and "num_ctx" in r.getMessage() for r in caplog.records)
    m = scope.metrics()
    assert m["prompt_eval_count"] == 7000 and m["eval_count"] == 900 and m["model"] == "m"


def test_invoke_llm_retries_5xx_then_succeeds():
    seq = [_HTTPError(502), SimpleNamespace(content="ok", response_metadata={})]

    def invoke(messages):
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with resilience.use_run(resilience.RunContext("r")), resilience.step_scope("be", "m") as scope:
        assert llm.invoke_llm(SimpleNamespace(invoke=invoke), [], kind="report", model="m").content == "ok"
    assert scope.retries == 1


# ── M9: hủy / hạn chót giữa các file ───────────────────────────────────────────

FILES = [
    {"filename": f"src/f{i}.ts", "description": f"file {i}", "language": "typescript"} for i in range(4)
]


def _setup_multi(monkeypatch, on_gen):
    monkeypatch.setattr(workflow, "_plan_code_files", lambda *a, **k: [dict(f) for f in FILES])
    generated = []

    def fake_gen(filename, *a, **k):
        generated.append(filename)
        on_gen(filename, generated)
        return f"// {filename}"

    monkeypatch.setattr(workflow, "_generate_one_file", fake_gen)
    return generated


def _multi():
    return workflow._generate_artifacts_multi_turn(
        "fe", workflow.AGENTS["fe"], "http://x", "ctx", "Build", ["react"], "", tl_output=None,
    )


def test_multi_file_loop_stops_on_cancel(monkeypatch):
    ctx = resilience.RunContext("r")

    def on_gen(filename, generated):
        if len(generated) == 1:
            ctx.cancel_event.set()

    generated = _setup_multi(monkeypatch, on_gen)
    with resilience.use_run(ctx), pytest.raises(resilience.WorkflowCancelled):
        _multi()
    assert generated == ["src/f0.ts"]


def test_multi_file_loop_deadline_returns_partial_output(monkeypatch):
    ctx = resilience.RunContext("r", max_seconds=1)

    def on_gen(filename, generated):
        if len(generated) == 2:
            ctx.deadline = time.monotonic() - 1      # hết hạn chót sau file thứ 2

    generated = _setup_multi(monkeypatch, on_gen)
    with resilience.use_run(ctx), resilience.step_scope("fe", "m") as scope:
        out = _multi()
    assert generated == ["src/f0.ts", "src/f1.ts"]
    assert "### FILE: src/f1.ts" in out and "### FILE: src/f2.ts" not in out
    assert "`src/f2.ts` — skipped — workflow time budget exhausted" in out
    assert scope.extra["files_generated"] == 2


def test_multi_file_deadline_before_any_file_raises(monkeypatch):
    _setup_multi(monkeypatch, lambda *a: None)
    ctx = resilience.RunContext("r", deadline=time.monotonic() - 1, max_seconds=1)
    with resilience.use_run(ctx), pytest.raises(resilience.WorkflowDeadlineExceeded):
        _multi()


# ── _execute_step → StepResult có metric; lỗi bước không phải tín hiệu dừng ──


def test_run_single_step_returns_typed_result_with_metrics(monkeypatch):
    agent = dataclasses.replace(workflow.AGENTS["ba"], model="llama3.1:8b")
    monkeypatch.setitem(workflow.AGENTS, "ba", agent)

    class _Chat:
        def __init__(self, **kw):
            pass

        def invoke(self, messages):
            return SimpleNamespace(content="BA doc " * 50, response_metadata={"prompt_eval_count": 10, "eval_count": 20})

    monkeypatch.setattr(llm, "ChatOllama", _Chat)
    res = workflow.run_single_step(
        role="ba", user_input="Build", rag_enabled=False, ollama_base_url="http://x", return_result=True,
    )
    assert isinstance(res, resilience.StepResult) and res.ok
    for key in ("duration_s", "prompt_eval_count", "eval_count", "retries", "model"):
        assert key in res.metrics
    assert res.metrics["model"] == "llama3.1:8b" and res.metrics["eval_count"] == 20


def test_run_single_step_failure_is_typed_not_prefix_only(monkeypatch):
    class _Chat:
        def __init__(self, **kw):
            pass

        def invoke(self, messages):
            raise ValueError("model trả rác")

    monkeypatch.setattr(llm, "ChatOllama", _Chat)
    res = workflow.run_single_step(
        role="ba", user_input="Build", rag_enabled=False, ollama_base_url="http://x", return_result=True,
    )
    assert res.ok is False and "model trả rác" in res.error
    assert res.output.startswith("[LỖI")                 # UI vẫn dựa vào tiền tố (tương thích)
    assert res.extra.get("exception") == "ValueError"
