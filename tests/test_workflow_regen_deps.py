"""M11 — regen chạy lại role phụ thuộc bắc cầu theo thứ tự pipeline; phần còn lại → stale."""

from types import SimpleNamespace

import pytest

regen = pytest.importorskip("regen")
resilience = pytest.importorskip("resilience")
agents = pytest.importorskip("agents")

ALL = set(agents.WORKFLOW_STEPS)


def test_dependents_closure_is_transitive():
    closure = regen.dependents_closure({"dba"})
    assert {"dba", "be", "da", "tech_lead", "tester", "devsecops", "clarifier"} <= closure
    assert "fe" not in closure and "sa" not in closure


def test_plan_regen_reruns_eligible_dependents_in_pipeline_order():
    to_run, stale = regen.plan_regen(["be", "dba"], ALL)
    assert to_run == ["dba", "be", "da", "tech_lead", "devsecops"]   # thứ tự pipeline, không trùng
    assert stale == ["tester"]                                        # không đủ điều kiện regen
    assert "clarifier" not in to_run and "clarifier" not in stale


def test_plan_regen_only_reruns_dependents_that_already_ran():
    to_run, stale = regen.plan_regen(["fe"], {"fe", "be", "clarifier"})
    assert to_run == ["fe", "be"]
    assert stale == []


def _record(outputs):
    return SimpleNamespace(
        workflow_id="wf", step_outputs=dict(outputs), failed_steps=[], stale_steps=[],
        step_errors={}, step_metrics={}, static_checks={}, artifacts={}, current_step=None, error=None,
    )


def _deps(record, calls, *, regen_list, results=None, loops=1, cancel=lambda: False):
    results = results or {}

    def run_single_step(role, prev_outputs, failed_roles, return_result, **kw):
        calls.append((role, dict(prev_outputs)))
        value = results.get(role, f"{role} v2")
        if isinstance(value, BaseException):
            raise value
        return value

    return regen.RegenDeps(
        run_single_step=run_single_step,
        parse_regen_list=lambda text: list(regen_list) if text == "clar v1" else [],
        extract_artifacts=lambda role, out, wid: [{"filename": f"{role}.ts"}],
        persist=lambda rec: None,
        cancel_requested=cancel,
        mark_running=lambda: None,
        artifact_roles=frozenset({"fe", "be", "dba", "tech_lead", "devsecops", "mobile"}),
        loops=loops,
        step_kwargs={"user_input": "x"},
    )


def test_run_regen_loop_reruns_dependents_with_updated_context():
    outputs = {r: f"{r} v1" for r in ("sa", "dba", "be", "tech_lead", "tester", "devsecops")}
    outputs["clarifier"] = "clar v1"
    rec = _record(outputs)
    calls = []
    regen.run_regen_loop(rec, {}, _deps(rec, calls, regen_list=["dba"]))
    order = [c[0] for c in calls]
    assert order == ["dba", "be", "tech_lead", "devsecops", "clarifier"]
    # be thấy output MỚI của dba (dependents dùng context đã cập nhật).
    be_ctx = dict(calls)["be"]
    assert be_ctx["dba"] == "dba v2"
    assert rec.step_outputs["devsecops"] == "devsecops v2" and rec.step_outputs["clarifier"] == "clarifier v2"
    assert rec.stale_steps == ["tester"]
    assert rec.artifacts["be"] == [{"filename": "be.ts"}]
    assert rec.current_step is None


def test_failed_regen_keeps_old_output_and_marks_stale():
    rec = _record({"be": "be v1", "tech_lead": "tl v1", "clarifier": "clar v1"})
    calls = []
    bad = resilience.StepResult("be", False, "[LỖI trong be] x", "boom", {"duration_s": 1.0})
    regen.run_regen_loop(rec, {}, _deps(rec, calls, regen_list=["be"], results={"be": bad}))
    assert rec.step_outputs["be"] == "be v1"
    assert "be" in rec.stale_steps
    assert rec.step_metrics["be"]["regen"] is True


def test_regen_success_clears_failed_and_metrics_recorded():
    rec = _record({"be": "[LỖI trong be] old", "clarifier": "clar v1"})
    rec.failed_steps = ["be"]
    rec.step_errors = {"be": "old"}
    node_errors = {"be": "Bước 'be' thất bại: old"}
    ok = resilience.StepResult("be", True, "be v2", None, {"duration_s": 2.0, "model": "m"})
    regen.run_regen_loop(rec, node_errors, _deps(rec, [], regen_list=["be"], results={"be": ok}))
    assert rec.failed_steps == [] and rec.step_errors == {} and node_errors == {}
    assert rec.step_metrics["be"] == {"duration_s": 2.0, "model": "m", "regen": True}


def test_interrupt_propagates_out_of_regen_loop():
    rec = _record({"be": "be v1", "clarifier": "clar v1"})
    deps = _deps(rec, [], regen_list=["be"], results={"be": resilience.WorkflowCancelled("x")})
    with pytest.raises(resilience.WorkflowCancelled):
        regen.run_regen_loop(rec, {}, deps)


def test_coerce_result_accepts_legacy_strings():
    assert regen.coerce_result("be", "ok").ok
    res = regen.coerce_result("be", "[LỖI trong be] boom\nmore")
    assert not res.ok and res.error == "[LỖI trong be] boom"
