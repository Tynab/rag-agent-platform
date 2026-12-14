"""AUTH + M12 + L7 — Bearer token, TrustedHost, BIND_ADDR, giới hạn body và field request."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

agent_security = pytest.importorskip("agent_security")
artifacts = pytest.importorskip("artifacts")

ROOT = Path(__file__).resolve().parent.parent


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
TOKEN = "t0ken-for-tests"


@pytest.fixture()
def senv(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKFLOW_DB_PATH", str(tmp_path / "db" / "w.sqlite3"))
    monkeypatch.setattr(app_mod, "_store", None)
    monkeypatch.setattr(app_mod, "_run_queue", None)
    monkeypatch.setattr(app_mod, "_RESUME_ON_RESTART", False)
    monkeypatch.setattr(app_mod, "MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(artifacts, "ARTIFACT_BASE", str(tmp_path / "artifacts"))
    monkeypatch.setattr(app_mod, "_validate_models_on_startup", lambda: None)
    monkeypatch.setattr(app_mod, "AGENT_API_TOKEN", TOKEN)
    monkeypatch.setattr(app_mod, "ALLOWED_HOSTS", ["localhost", "127.0.0.1", "agent-api", "testserver"])
    monkeypatch.setattr(app_mod, "run_single_step", lambda **kw: "OUT")
    yield
    queue = app_mod._run_queue
    if queue is not None:
        queue.close(timeout=10)


AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_protected_routes_require_bearer(senv):
    with TestClient(app_mod.app) as client:
        for method, path in [("get", "/workflows"), ("get", "/agents"), ("get", "/metrics"),
                             ("get", "/health/ready"), ("post", "/workflow/run")]:
            r = getattr(client, method)(path)
            assert r.status_code == 401, (path, r.status_code)
            assert r.headers["www-authenticate"] == "Bearer"
        assert client.get("/workflows", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/workflows", headers={"Authorization": TOKEN}).status_code == 401
        assert client.get("/workflows", headers=AUTH).status_code == 200


def test_health_and_ui_are_public(senv):
    with TestClient(app_mod.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ui").status_code == 200
        assert client.get("/ui/").status_code == 200
        # Asset tĩnh: không bị 401 (404 nếu không có file là được).
        assert client.get("/ui/static/does-not-exist.js").status_code == 404


def test_empty_token_disables_auth(senv, monkeypatch):
    monkeypatch.setattr(app_mod, "AGENT_API_TOKEN", "")
    with TestClient(app_mod.app) as client:
        assert client.get("/workflows").status_code == 200


def test_untrusted_host_is_rejected(senv):
    with TestClient(app_mod.app) as client:
        assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400
        assert client.get("/health", headers={"Host": "agent-api:8100"}).status_code == 200


def test_allowed_hosts_parsing_and_wildcards():
    assert agent_security.parse_allowed_hosts(None) == ["localhost", "127.0.0.1", "agent-api"]
    assert agent_security.parse_allowed_hosts(" a.com , B.com ") == ["a.com", "b.com"]
    assert agent_security.host_allowed("anything:1", ["*"])
    assert agent_security.host_allowed("x.corp.local", ["*.corp.local"])
    assert not agent_security.host_allowed("corp.local.evil", ["*.corp.local"])
    assert agent_security.host_allowed("[::1]:8100", ["::1"])


def test_startup_refuses_public_bind_without_token():
    assert agent_security.check_startup_security("", "") is False
    assert agent_security.check_startup_security("", "127.0.0.1") is False
    assert agent_security.check_startup_security("", "::1") is False
    assert agent_security.check_startup_security("tok", "0.0.0.0") is True
    with pytest.raises(RuntimeError) as ei:
        agent_security.check_startup_security("", "0.0.0.0")
    assert "AGENT_API_TOKEN" in str(ei.value) and "từ chối" in str(ei.value)


def test_app_import_fails_fast_on_public_bind_without_token(tmp_path):
    env = {**os.environ, "AGENT_API_TOKEN": "", "BIND_ADDR": "0.0.0.0",
           "WORKFLOW_DB_PATH": str(tmp_path / "w.sqlite3")}
    code = (
        "import sys; sys.path.insert(0, 'agent-api');"
        "import importlib.util as u; s=u.spec_from_file_location('a', 'agent-api/app.py');"
        "m=u.module_from_spec(s); s.loader.exec_module(m)"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "AGENT_API_TOKEN" in proc.stderr


# ── M12: kích thước body + giới hạn field ───────────────────────────────────────


def test_body_size_limit_returns_413(senv, monkeypatch):
    monkeypatch.setattr(app_mod, "MAX_REQUEST_BYTES", 200)
    with TestClient(app_mod.app) as client:
        r = client.post("/workflow/run", json={"user_input": "x" * 500}, headers=AUTH)
        assert r.status_code == 413
        # Body chunked (không Content-Length) vẫn bị chặn khi đọc.
        r = client.post("/agent/ba", content=iter([b'{"user_input": "', b"y" * 400, b'"}']),
                        headers={**AUTH, "Content-Type": "application/json"})
        assert r.status_code == 413


@pytest.mark.parametrize(
    "body",
    [
        {"user_input": "   \n\t "},                                   # L7: chỉ khoảng trắng
        {"user_input": "x" * 20_001},
        {"user_input": "ok", "project": "p" * 129},
        {"user_input": "ok", "tech_stack": ["a"] * 31},
        {"user_input": "ok", "tech_stack": ["x" * 65]},
        {"user_input": "ok", "tech_stack": ["  "]},
        {"user_input": "ok", "rag_top_k": 0},
    ],
)
def test_workflow_request_limits_return_422(senv, body):
    with TestClient(app_mod.app) as client:
        assert client.post("/workflow/run", json=body, headers=AUTH).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"user_input": " "},
        {"user_input": "ok", "extra_context": "c" * 20_001},
        {"user_input": "ok", "prev_outputs": {f"r{i}": "x" for i in range(21)}},
        {"user_input": "ok", "prev_outputs": {"ba": "x" * 50_001}},
        {"user_input": "ok", "prev_outputs": {"r" * 33: "x"}},
    ],
)
def test_agent_request_limits_return_422(senv, body):
    with TestClient(app_mod.app) as client:
        assert client.post("/agent/ba", json=body, headers=AUTH).status_code == 422


def test_input_is_stripped_before_use(senv):
    req = app_mod.WorkflowRunRequest(user_input="  hello  ", project="  ", tech_stack=[" react "])
    assert req.user_input == "hello" and req.project is None and req.tech_stack == ["react"]
