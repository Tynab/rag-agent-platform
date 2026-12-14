"""L5 + M9 + M10 + M12 + M14 + H6 + P4 (phía app) — status nhẹ/ETag, JSONL rotation, /metrics,
/health/ready, resume sau restart, hàng đợi giới hạn, /agent qua hàng đợi, circuit breaker."""

import asyncio
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

artifacts = pytest.importorskip("artifacts")
resilience = pytest.importorskip("resilience")

ROOT = Path(__file__).resolve().parent.parent
WAIT = 20


def _load_agent_app():
    name = "agent_api_app"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "agent-api" / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        module.ALLOWED_HOSTS = [*module.ALLOWED_HOSTS, "testserver"]
    return sys.modules[name]


app_mod = _load_agent_app()


def _node(role, output, ok=True, metrics=None, error=None, extra=None):
    meta = {"ok": ok, "error": error, "metrics": metrics or {"duration_s": 1.5, "model": "m", "retries": 0,
                                                             "prompt_eval_count": 10, "eval_count": 20}}
    meta.update(extra or {})
    out = {"step_outputs": {role: output}, "completed_steps": [role], "step_meta": {role: meta}}
    if not ok:
        out["error"] = f"Bước '{role}' thất bại: {error}"
    return {role: out}


class _Graph:
    def __init__(self, nodes, before=None):
        self.nodes = nodes
        self.before = before or {}
        self.states = []

    def stream(self, state, stream_mode="updates"):
        self.states.append(state)
        for i, node in enumerate(self.nodes):
            if i in self.before:
                self.before[i](state)
            if isinstance(node, BaseException):
                raise node
            yield node


@pytest.fixture()
def oenv(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKFLOW_DB_PATH", str(tmp_path / "db" / "w.sqlite3"))
    monkeypatch.setattr(app_mod, "_store", None)
    monkeypatch.setattr(app_mod, "_run_queue", None)
    monkeypatch.setattr(app_mod, "_RESUME_ON_RESTART", False)
    monkeypatch.setattr(app_mod, "_WORKFLOW_MAX_QUEUE", 0)
    monkeypatch.setattr(app_mod, "_CLARIFIER_REGEN_LOOPS", 0)
    monkeypatch.setattr(app_mod, "_WORKFLOW_MAX_SECONDS", 0)
    monkeypatch.setattr(app_mod, "AGENT_API_TOKEN", "")
    monkeypatch.setattr(app_mod, "MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(artifacts, "ARTIFACT_BASE", str(tmp_path / "artifacts"))
    monkeypatch.setattr(app_mod, "_validate_models_on_startup", lambda: None)
    monkeypatch.setattr(app_mod, "_extract_artifacts", lambda role, out, wid: [])

    class E:
        tmp = tmp_path

        @staticmethod
        def use_graph(graph):
            monkeypatch.setattr(app_mod, "get_workflow", lambda: graph)
            return graph

    yield E
    queue = app_mod._run_queue
    if queue is not None:
        assert queue.close(timeout=WAIT)


def _wait(wid):
    deadline = time.monotonic() + WAIT
    queue = app_mod._get_run_queue()
    while queue.state(wid) is not None:
        assert time.monotonic() < deadline
        time.sleep(0.005)


def _run(client, **body):
    r = client.post("/workflow/run", json={"user_input": "Build CRM", "project": "crm", **body})
    assert r.status_code == 200, r.text
    wid = r.json()["workflow_id"]
    _wait(wid)
    return wid


# ── L5: GET /workflow/{id}/status ───────────────────────────────────────────────


def test_status_endpoint_shape_without_step_outputs(oenv):
    oenv.use_graph(_Graph([
        _node("ba", "BA doc"),
        _node("be", "[LỖI trong be] boom", ok=False, error="boom",
              extra={"static_checks": [{"file": "Dockerfile", "check": "latest-tag"}]}),
    ]))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        r = client.get(f"/workflow/{wid}/status")
    assert r.status_code == 200
    body = r.json()
    assert "step_outputs" not in body and "user_input" not in body
    assert body["workflow_id"] == wid and body["status"] == "completed"
    assert body["completed_steps"] == ["ba", "be"] and body["failed_steps"] == ["be"]
    assert body["progress"]["completed"] == 2 and body["progress"]["total"] == len(app_mod.WORKFLOW_STEPS)
    steps = {s["role"]: s for s in body["steps"]}
    assert steps["ba"]["status"] == "completed" and steps["ba"]["output_chars"] == len("BA doc")
    assert steps["ba"]["metrics"]["duration_s"] == 1.5 and steps["ba"]["metrics"]["eval_count"] == 20
    assert steps["be"]["status"] == "failed" and steps["be"]["error"] == "boom"
    assert steps["be"]["static_check_count"] == 1
    assert steps["pm"]["status"] == "skipped"
    for key in ("current_step", "stale_steps", "revision", "resume_attempts", "queue_position",
                "cancel_requested", "artifacts", "created_at", "completed_at", "error", "project"):
        assert key in body
    assert r.headers["etag"].startswith('"') and r.headers["cache-control"] == "no-cache"


def test_status_etag_304_and_change_detection(oenv):
    oenv.use_graph(_Graph([_node("ba", "BA doc")]))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        r1 = client.get(f"/workflow/{wid}/status")
        etag = r1.headers["etag"]
        r2 = client.get(f"/workflow/{wid}/status", headers={"If-None-Match": etag})
        assert r2.status_code == 304 and r2.content == b"" and r2.headers["etag"] == etag
        assert client.get(f"/workflow/{wid}/status", headers={"If-None-Match": f'W/{etag}, "x"'}).status_code == 304
        assert client.get(f"/workflow/{wid}/status", headers={"If-None-Match": '"other"'}).status_code == 200
        # Record thay đổi → ETag mới.
        rec = app_mod._load_workflow(wid)
        rec.error = "changed"
        app_mod._store_workflow(rec)
        r3 = client.get(f"/workflow/{wid}/status", headers={"If-None-Match": etag})
        assert r3.status_code == 200 and r3.headers["etag"] != etag
    # Full record vẫn có metric mới (additive).
    assert rec.step_metrics["ba"]["model"] == "m" and rec.revision >= 1


def test_full_record_keeps_ui_contract_and_new_fields(oenv):
    oenv.use_graph(_Graph([_node("ba", "BA doc")]))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        body = client.get(f"/workflow/{wid}").json()
    assert body["step_outputs"] == {"ba": "BA doc"}                 # vẫn là chuỗi
    for key in ("step_metrics", "step_errors", "static_checks", "stale_steps", "current_step", "revision"):
        assert key in body


@pytest.mark.parametrize("wid", ["..%2F..%2Fetc", "a" * 100, "bad id", "x;y"])
def test_invalid_workflow_id_is_404(oenv, wid):
    with TestClient(app_mod.app) as client:
        for path in (f"/workflow/{wid}", f"/workflow/{wid}/status", f"/workflow/{wid}/artifacts"):
            assert client.get(path).status_code == 404, path
        assert client.post(f"/workflow/{wid}/cancel").status_code == 404


def test_non_uuid_unknown_id_does_not_scan_disk(oenv, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("disk scan cho id không phải UUID")

    monkeypatch.setattr(app_mod, "_find_logged_run", boom)
    with TestClient(app_mod.app) as client:
        assert client.get("/workflow/legacy-short-id/status").status_code == 404


def test_runs_log_rotation_and_lookup_in_rotated_files(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_RUNS_LOG_MAX_BYTES", 600)
    monkeypatch.setattr(app_mod, "_RUNS_LOG_BACKUPS", 2)
    ids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(12)]
    for wid in ids:
        app_mod._log_workflow_run(workflow_id=wid, project="p", user_input="u" * 50, completed_steps=["ba"],
                                  status="completed", error=None, duration_seconds=1.0)
    files = app_mod._runs_log_files()
    assert 1 < len(files) <= 3                                       # current + 2 backups
    assert all(f.stat().st_size <= 600 + 400 for f in files)
    newest = app_mod._find_logged_run(ids[-1])
    assert newest is not None and newest["status"] == "completed"
    in_backup = [w for w in ids if w not in files[0].read_text()]
    found = [w for w in in_backup if app_mod._find_logged_run(w)]
    assert found, "run trong file đã xoay vẫn phải tìm được"
    assert app_mod._find_logged_run(ids[0]) is None or len(files) == 3


# ── M14: /metrics + /health/ready ───────────────────────────────────────────────


def test_metrics_endpoint_exposes_prometheus_series(oenv):
    pytest.importorskip("prometheus_client")
    oenv.use_graph(_Graph([_node("ba", "BA doc")]))
    with TestClient(app_mod.app) as client:
        _run(client)
        r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    for series in ("agent_workflows{", "agent_queue_depth", "agent_active_runs",
                   "agent_step_duration_seconds", "agent_llm_call_duration_seconds",
                   "agent_workflows_finished_total"):
        assert series in text, series
    assert 'agent_workflows{status="completed"} 1.0' in text


def test_health_ready_checks_ollama_and_sqlite(oenv, monkeypatch):
    import requests

    class _OK:
        def raise_for_status(self):
            pass

    calls = []
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: calls.append((url, timeout)) or _OK())
    with TestClient(app_mod.app) as client:
        r = client.get("/health/ready")
        assert r.status_code == 200 and r.json()["status"] == "ready"
        assert calls[0][0].endswith("/api/tags") and calls[0][1] <= 5

        def down(url, timeout=None):
            raise requests.ConnectionError("refused")

        monkeypatch.setattr(requests, "get", down)
        r = client.get("/health/ready")
        assert r.status_code == 503
        body = r.json()
        assert body["status"] == "not_ready" and body["checks"]["ollama"]["ok"] is False
        assert body["checks"]["sqlite"]["ok"] is True
        assert client.get("/health").status_code == 200          # liveness không phụ thuộc Ollama


# ── P4: circuit breaker → failed; M9: hủy / hạn chót giữa node ─────────────────


def test_circuit_breaker_fails_workflow_with_clear_error(oenv):
    oenv.use_graph(_Graph([_node("ba", "BA doc"), resilience.CircuitOpenError("3 lỗi hạ tầng liên tiếp")]))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        body = client.get(f"/workflow/{wid}").json()
    assert body["status"] == "failed"
    assert body["error"].startswith(app_mod.CIRCUIT_OPEN_ERROR) and "3 lỗi hạ tầng" in body["error"]
    assert body["step_outputs"]["ba"] == "BA doc"


def test_deadline_inside_node_completes_with_timeout_marker(oenv):
    oenv.use_graph(_Graph([_node("ba", "BA doc"), resilience.WorkflowDeadlineExceeded("x")]))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        body = client.get(f"/workflow/{wid}").json()
    assert body["status"] == "completed" and "[Timeout" in body["error"]


def test_cancel_sets_run_event_seen_inside_node(oenv):
    seen = {}

    def cancel_now(state):
        assert app_mod.cancel_workflow(state["run_id"])["status"] == "running"
        ctx = resilience.get_run(state["run_id"])
        seen["event"] = ctx is not None and ctx.cancel_event.is_set()
        raise resilience.WorkflowCancelled("stop")

    oenv.use_graph(_Graph([_node("ba", "BA doc"), _node("pm", "PM")], before={1: cancel_now}))
    with TestClient(app_mod.app) as client:
        wid = _run(client)
        body = client.get(f"/workflow/{wid}").json()
    assert seen["event"] is True
    assert body["status"] == "cancelled" and body["completed_steps"] == ["ba"]
    assert resilience.get_run(wid) is None                            # đã gỡ đăng ký


def test_default_workflow_max_seconds(monkeypatch):
    monkeypatch.delenv("WORKFLOW_MAX_SECONDS", raising=False)
    assert app_mod._env_int("WORKFLOW_MAX_SECONDS", 7200) == 7200
    monkeypatch.setenv("WORKFLOW_MAX_SECONDS", "0")
    assert app_mod._env_int("WORKFLOW_MAX_SECONDS", 7200) == 0       # 0 = không giới hạn (tường minh)


# ── M10: resume sau restart ─────────────────────────────────────────────────────


def _seed(wid, status, **extra):
    rec = app_mod.WorkflowRecord(workflow_id=wid, status=status, project="crm", user_input="Build CRM",
                                 created_at="2026-01-01T00:00:00+00:00", **extra)
    app_mod._store_workflow(rec)


def test_interrupted_run_resumes_skipping_completed_steps(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_RESUME_ON_RESTART", True)
    graph = oenv.use_graph(_Graph([_node("pm", "PM doc")]))
    wid = "6f1c2b9e-1111-4222-8333-444455556666"
    _seed(wid, "running", completed_steps=["ba"], step_outputs={"ba": "BA saved"}, tech_stack=["nestjs"])
    with TestClient(app_mod.app) as client:
        _wait(wid)
        body = client.get(f"/workflow/{wid}").json()
    state = graph.states[0]
    assert state["skip_roles"] == ["ba"] and state["step_outputs"]["ba"] == "BA saved"
    assert state["tech_stack"] == ["nestjs"] and state["run_id"] == wid
    assert body["status"] == "completed" and body["resume_attempts"] == 1
    assert body["completed_steps"] == ["ba", "pm"] and body["step_outputs"]["ba"] == "BA saved"


def test_resume_gives_up_after_max_attempts(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_RESUME_ON_RESTART", True)
    graph = oenv.use_graph(_Graph([_node("pm", "PM doc")]))
    wid = "6f1c2b9e-1111-4222-8333-444455557777"
    _seed(wid, "running", resume_attempts=app_mod._MAX_RESUME_ATTEMPTS)
    with TestClient(app_mod.app) as client:
        body = client.get(f"/workflow/{wid}").json()
    assert graph.states == []
    assert body["status"] == "failed" and body["error"] == app_mod.RESUME_EXHAUSTED_ERROR


def test_resume_disabled_marks_interrupted(oenv):
    graph = oenv.use_graph(_Graph([_node("pm", "PM doc")]))
    wid = "6f1c2b9e-1111-4222-8333-444455558888"
    _seed(wid, "pending")
    with TestClient(app_mod.app) as client:
        body = client.get(f"/workflow/{wid}").json()
    assert graph.states == [] and body["status"] == "failed"


def test_resume_reruns_previously_failed_step(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_RESUME_ON_RESTART", True)
    graph = oenv.use_graph(_Graph([_node("pm", "PM ok now")]))
    wid = "6f1c2b9e-1111-4222-8333-444455559999"
    _seed(wid, "running", completed_steps=["ba", "pm"], failed_steps=["pm"],
          step_outputs={"ba": "BA", "pm": "[LỖI trong pm] x"}, step_errors={"pm": "x"})
    with TestClient(app_mod.app) as client:
        _wait(wid)
        body = client.get(f"/workflow/{wid}").json()
    assert graph.states[0]["skip_roles"] == ["ba"]
    assert body["failed_steps"] == [] and body["step_outputs"]["pm"] == "PM ok now"


# ── M12: hàng đợi giới hạn; H6: /agent qua hàng đợi ────────────────────────────


def test_queue_full_returns_429_for_workflows_and_agent_steps(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_WORKFLOW_MAX_QUEUE", 1)
    monkeypatch.setattr(app_mod, "_WORKFLOW_CONCURRENCY", 1)
    release = threading.Event()
    started = threading.Event()

    def block(state):
        started.set()
        assert release.wait(WAIT)

    oenv.use_graph(_Graph([_node("ba", "BA")], before={0: block}))
    with TestClient(app_mod.app) as client:
        a = client.post("/workflow/run", json={"user_input": "a"}).json()["workflow_id"]
        assert started.wait(WAIT)
        b = client.post("/workflow/run", json={"user_input": "b"})
        assert b.status_code == 200 and b.json()["queue_position"] == 1
        c = client.post("/workflow/run", json={"user_input": "c"})
        assert c.status_code == 429 and "Retry-After" in c.headers
        assert client.post("/agent/ba", json={"user_input": "x"}).status_code == 429
        assert app_mod._get_store().count_by_status().get("pending", 0) == 1   # không có record mồ côi
        release.set()
        _wait(a)
        _wait(b.json()["workflow_id"])


def test_agent_step_runs_in_queue_worker(oenv, monkeypatch):
    seen = {}

    def fake(**kw):
        seen["thread"] = threading.current_thread().name
        seen["run"] = resilience.current_run().run_id
        seen["return_result"] = kw.get("return_result")
        return resilience.StepResult(kw["role"], True, "BA out", None, {"duration_s": 0.1})

    monkeypatch.setattr(app_mod, "run_single_step", fake)
    with TestClient(app_mod.app) as client:
        r = client.post("/agent/ba", json={"user_input": "x"})
    assert r.status_code == 200 and r.json()["output"] == "BA out" and r.json()["metrics"] == {"duration_s": 0.1}
    assert seen["thread"].startswith("workflow-worker") and seen["run"].startswith("agent-ba-")
    assert seen["return_result"] is True


@pytest.mark.parametrize(
    "exc, code",
    [(resilience.WorkflowDeadlineExceeded("late"), 504), (resilience.CircuitOpenError("down"), 503)],
)
def test_agent_step_interrupts_map_to_http(oenv, monkeypatch, exc, code):
    def fake(**kw):
        raise exc

    monkeypatch.setattr(app_mod, "run_single_step", fake)
    with TestClient(app_mod.app) as client:
        assert client.post("/agent/ba", json={"user_input": "x"}).status_code == code


def test_agent_step_typed_failure_is_500(oenv, monkeypatch):
    monkeypatch.setattr(
        app_mod, "run_single_step",
        lambda **kw: resilience.StepResult("ba", False, "[LỖI trong ba] x", "boom", {}, {"exception": "ValueError"}),
    )
    with TestClient(app_mod.app) as client:
        r = client.post("/agent/ba", json={"user_input": "x"})
    assert r.status_code == 500 and r.json()["detail"] == "boom"


def test_agent_step_client_disconnect_cancels_job(oenv, monkeypatch):
    monkeypatch.setattr(app_mod, "_AGENT_POLL_SECONDS", 0.005)
    observed = threading.Event()

    def slow(**kw):
        ctx = resilience.current_run()
        if ctx.cancel_event.wait(WAIT):
            observed.set()
        ctx.check()

    monkeypatch.setattr(app_mod, "run_single_step", slow)

    class _Req:
        async def is_disconnected(self):
            return True

    async def call():
        return await app_mod.run_agent_step("ba", app_mod.AgentStepRequest(user_input="x"), _Req())

    with TestClient(app_mod.app):
        with pytest.raises(HTTPException) as ei:
            asyncio.run(call())
        assert ei.value.status_code == 499
        assert observed.wait(WAIT)                     # job trong worker thấy cờ hủy và dừng


def test_record_json_is_backward_compatible(oenv):
    # Bản ghi cũ (không có field mới) vẫn parse được.
    old = {"workflow_id": "w", "status": "completed", "project": None, "user_input": "u",
           "created_at": "2026-01-01T00:00:00+00:00", "step_outputs": {"ba": "x"}, "completed_steps": ["ba"]}
    rec = app_mod.WorkflowRecord.model_validate(json.loads(json.dumps(old)))
    assert rec.step_metrics == {} and rec.resume_attempts == 0 and rec.rag_enabled is True
