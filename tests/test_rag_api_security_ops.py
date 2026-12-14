"""AUTH / TrustedHost / L3 (500 an toàn + request id) / M14 (health deep, metrics) / M5 (job nền, 409)."""

import importlib.util
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "s3cret-token"


def _load_rag_app():
    os.environ.setdefault("ALLOWED_HOSTS", "localhost,127.0.0.1,rag-api,testserver")
    name = "rag_api_app"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "rag-api" / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


rag_app = _load_rag_app()
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture()
def client(monkeypatch, tmp_path):
    (tmp_path / "crm").mkdir()
    monkeypatch.setattr(rag_app, "RAG_API_TOKEN", TOKEN)
    monkeypatch.setattr(rag_app, "GRAPH_ENABLED", False)
    monkeypatch.setattr(rag_app, "get_projects", lambda: ["crm"])

    class _Store:
        def collection_exists(self, _name):
            return False

    monkeypatch.setattr(rag_app, "get_qdrant_client", lambda: _Store())
    return TestClient(rag_app.app)


# ── AUTH ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/projects", "/metrics", "/graph/status", "/ingest/jobs/x"])
def test_protected_get_routes_require_bearer(client, path):
    r = client.get(path)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.headers.get("x-request-id")


@pytest.mark.parametrize("path", ["/ask", "/retrieve", "/ingest", "/reset-ingest"])
def test_protected_post_routes_require_bearer(client, path):
    assert client.post(path, json={"question": "q"}).status_code == 401
    bad = client.post(path, json={"question": "q"}, headers={"Authorization": "Bearer wrong"})
    assert bad.status_code == 401
    basic = client.post(path, json={"question": "q"}, headers={"Authorization": f"Basic {TOKEN}"})
    assert basic.status_code == 401


def test_health_is_public_and_valid_token_passes(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["auth_enabled"] is True
    assert "neo4j_connected" not in r.json()["graph"]  # /health rẻ: không ping Neo4j
    assert client.get("/projects", headers=AUTH).json()["projects"]["crm"]["indexed"] is False
    lower = client.get("/projects", headers={"authorization": f"bearer {TOKEN}"})
    assert lower.status_code == 200


def test_post_health_is_not_public(client):
    assert client.post("/health").status_code == 401


def test_empty_token_disables_auth(client, monkeypatch):
    monkeypatch.setattr(rag_app, "RAG_API_TOKEN", "")
    assert client.get("/projects").status_code == 200
    assert client.get("/health").json()["auth_enabled"] is False


def test_trusted_host_rejects_unknown_host(client):
    r = client.get("/health", headers={"Host": "evil.example.com"})
    assert r.status_code == 400
    assert client.get("/health", headers={"Host": "rag-api:8000"}).status_code == 200


# ── L3: lỗi 500 không lộ str(exc), có request id ────────────────────────────

def test_internal_error_hides_exception_text_and_returns_request_id(client, monkeypatch, caplog):
    def boom(**_kw):
        raise RuntimeError("password=hunter2 at /secret/path")

    monkeypatch.setattr(rag_app, "ingest", boom)
    with caplog.at_level(logging.ERROR, logger="rag-api"):
        r = client.post("/ingest", json={"project": "crm"}, headers=AUTH)
    assert r.status_code == 500
    body = r.json()
    assert "hunter2" not in r.text and "secret" not in r.text
    rid = body["request_id"]
    assert len(rid) == 32 and r.headers["x-request-id"] == rid and rid in body["detail"]
    assert rid in caplog.text and "hunter2" in caplog.text  # chi tiết chỉ nằm trong log


def test_unhandled_error_also_sanitised(client, monkeypatch):
    def boom():
        raise ValueError("leaky detail")

    monkeypatch.setattr(rag_app, "get_projects", boom)
    r = client.get("/projects", headers=AUTH)
    assert r.status_code == 500 and "leaky" not in r.text
    assert r.json()["request_id"] == r.headers["x-request-id"]


def test_incoming_request_id_is_echoed_when_safe(client):
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"
    r = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["x-request-id"] != "bad id\nwith newline"


def test_question_logged_only_at_debug(client, monkeypatch, caplog):
    monkeypatch.setattr(rag_app, "embed_texts", lambda texts, is_query=False: [[0.1, 0.2]])

    class _Store:
        def collection_exists(self, _name):
            return False

    monkeypatch.setattr(rag_app, "get_qdrant_client", lambda: _Store())
    question = "lương của nhân viên Nguyễn Văn A là bao nhiêu"
    with caplog.at_level(logging.INFO, logger="rag-api"):
        client.post("/retrieve", json={"question": question, "project": "crm"}, headers=AUTH)
    assert question not in caplog.text and "sha256=" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="rag-api"):
        client.post("/retrieve", json={"question": question, "project": "crm"}, headers=AUTH)
    assert question in caplog.text


# ── M14: health deep + metrics ──────────────────────────────────────────────

def _fake_http_get(qdrant_ok=True, models=("qwen3-embedding:0.6b",)):
    def get(url, timeout):
        assert timeout <= rag_app._READY_TIMEOUT
        req = httpx.Request("GET", url)
        if url.endswith("/readyz"):
            if not qdrant_ok:
                raise httpx.ConnectError("refused", request=req)
            return httpx.Response(200, text="ok", request=req)
        return httpx.Response(200, json={"models": [{"name": m} for m in models]}, request=req)

    return get


def test_health_deep_ready(client, monkeypatch):
    monkeypatch.setattr(rag_app, "EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    monkeypatch.setattr(rag_app.httpx, "get", _fake_http_get())
    r = client.get("/health?deep=true")
    assert r.status_code == 200
    assert r.json()["checks"]["qdrant"]["ok"] and r.json()["checks"]["ollama"]["embedding_model_pulled"]


def test_health_deep_503_when_qdrant_down(client, monkeypatch):
    monkeypatch.setattr(rag_app, "EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    monkeypatch.setattr(rag_app.httpx, "get", _fake_http_get(qdrant_ok=False))
    r = client.get("/health?deep=true")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"
    assert r.json()["checks"]["qdrant"] == {"ok": False, "error": "ConnectError"}


def test_health_deep_503_when_embedding_model_missing(client, monkeypatch):
    monkeypatch.setattr(rag_app, "EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    monkeypatch.setattr(rag_app.httpx, "get", _fake_http_get(models=("llama3:latest",)))
    r = client.get("/health?deep=true")
    assert r.status_code == 503 and "chưa được pull" in r.json()["checks"]["ollama"]["error"]


def test_health_deep_includes_neo4j_when_graph_enabled(client, monkeypatch):
    monkeypatch.setattr(rag_app, "EMBEDDING_MODEL", "e")
    monkeypatch.setattr(rag_app.httpx, "get", _fake_http_get(models=("e:latest",)))
    monkeypatch.setattr(rag_app, "GRAPH_ENABLED", True)
    monkeypatch.setattr(rag_app, "_graph_module", types.SimpleNamespace(
        ping=lambda: False, NEO4J_URI="bolt://neo4j:7687", GRAPH_ENTITY_EXTRACTION=False))
    r = client.get("/health?deep=true")
    assert r.status_code == 503
    assert r.json()["graph"]["neo4j_connected"] is False


def test_health_deep_times_out_slow_check(client, monkeypatch):
    monkeypatch.setattr(rag_app, "_READY_TIMEOUT", 0.05)

    def slow():
        time.sleep(2)
        return {"ok": True}

    monkeypatch.setattr(rag_app, "_check_qdrant", slow)
    monkeypatch.setattr(rag_app, "_check_ollama", lambda: {"ok": True})
    started = time.monotonic()
    r = client.get("/health?deep=true")
    assert time.monotonic() - started < 1.5
    assert r.status_code == 503 and r.json()["checks"]["qdrant"]["error"] == "timeout"


def test_metrics_exposes_prometheus_series(client):
    client.get("/projects", headers=AUTH)
    r = client.get("/metrics", headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    for name in ("rag_http_request_duration_seconds", "rag_retrieve_hits", "rag_embed_duration_seconds",
                 "rag_rerank_duration_seconds", "rag_rerank_failures_total", "rag_ingest_chunks_total",
                 "rag_ingest_batches_total", "rag_ingest_failures_total"):
        assert name in text
    assert 'endpoint="/projects"' in text


# ── M5: job nền + 409 ───────────────────────────────────────────────────────

def _wait_job(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/ingest/jobs/{job_id}", headers=AUTH).json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("job không kết thúc")


def test_background_ingest_returns_202_and_job_completes(client, monkeypatch):
    calls = []
    monkeypatch.setattr(rag_app, "ingest", lambda project=None, reset=False: calls.append((project, reset)) or {"ok": 1})
    r = client.post("/reset-ingest", json={"project": "crm", "background": True}, headers=AUTH)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued" and body["status_url"] == f"/ingest/jobs/{body['job_id']}"
    job = _wait_job(client, body["job_id"])
    assert job["status"] == "succeeded" and job["result"] == {"ok": 1} and job["reset"] is True
    assert calls == [("crm", True)]


def test_background_job_failure_hides_exception(client, monkeypatch):
    def boom(project=None, reset=False):
        raise RuntimeError("internal secret")

    monkeypatch.setattr(rag_app, "ingest", boom)
    job_id = client.post("/ingest", json={"project": "crm", "background": True}, headers=AUTH).json()["job_id"]
    job = _wait_job(client, job_id)
    assert job["status"] == "failed" and "secret" not in job["error"] and job_id in job["error"]


def test_default_ingest_stays_synchronous(client, monkeypatch):
    monkeypatch.setattr(rag_app, "ingest", lambda project=None, reset=False: {"project": project, "reset": reset})
    r = client.post("/ingest", json={"project": "crm"}, headers=AUTH)
    assert r.status_code == 200 and r.json() == {"project": "crm", "reset": False}


def test_unknown_job_is_404(client):
    assert client.get("/ingest/jobs/nope", headers=AUTH).status_code == 404


def test_busy_project_returns_409(client, monkeypatch):
    def busy(project=None, reset=False):
        raise rag_app.ProjectBusyError("Project 'crm' đang được ingest")

    monkeypatch.setattr(rag_app, "ingest", busy)
    r = client.post("/ingest", json={"project": "crm"}, headers=AUTH)
    assert r.status_code == 409 and "đang được ingest" in r.json()["detail"]
    monkeypatch.setattr(rag_app, "is_project_busy", lambda p: True)
    r = client.post("/ingest", json={"project": "crm", "background": True}, headers=AUTH)
    assert r.status_code == 409


def test_job_registry_is_bounded(client, monkeypatch):
    monkeypatch.setattr(rag_app, "_MAX_JOBS", 3)
    monkeypatch.setattr(rag_app, "ingest", lambda project=None, reset=False: {})
    ids = []
    for _ in range(5):
        ids.append(client.post("/ingest", json={"project": "crm", "background": True}, headers=AUTH).json()["job_id"])
        _wait_job(client, ids[-1])
    assert len(rag_app._JOBS) <= 3 and ids[-1] in rag_app._JOBS and ids[0] not in rag_app._JOBS


def test_project_lock_rejects_concurrent_ingest_of_same_project(monkeypatch, tmp_path):
    ingest = sys.modules["ingest"]
    (tmp_path / "lockproj").mkdir()
    (tmp_path / "other").mkdir()
    monkeypatch.setattr(ingest, "RAW_DATA_DIR", str(tmp_path))
    started, release = threading.Event(), threading.Event()

    def slow_locked(project, project_dir, reset):
        started.set()
        release.wait(5)
        return {"project": project}

    monkeypatch.setattr(ingest, "_ingest_project_locked", slow_locked)
    results = []
    t = threading.Thread(target=lambda: results.append(ingest._ingest_project("lockproj")))
    t.start()
    assert started.wait(5)
    try:
        assert ingest.is_project_busy("lockproj") and not ingest.is_project_busy("other")
        with pytest.raises(ingest.ProjectBusyError):
            ingest._ingest_project("lockproj", reset=True)
        assert ingest._ingest_project("other") == {"project": "other"}  # project khác không bị chặn
    finally:
        release.set()
        t.join(5)
    assert results == [{"project": "lockproj"}] and not ingest.is_project_busy("lockproj")
