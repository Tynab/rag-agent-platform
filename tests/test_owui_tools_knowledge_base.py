"""Open WebUI tool yan_knowledge_base — timeout căn theo rag-api, gợi ý URL, nguồn.

HTTP tới rag-api được thay bằng hàm giả (monkeypatch requests.post của module tool).
"""

import pytest

requests = pytest.importorskip("requests")
tool_mod = pytest.importorskip("yan_knowledge_base")


class _Resp:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)


def test_default_timeout_covers_rag_api_llm_timeout():
    # /ask chỉ trả về khi CHAT_MODEL sinh xong; tool bỏ cuộc sớm thì Ollama vẫn sinh
    # tiếp và chiếm slot duy nhất → Valve phải >= OLLAMA_REQUEST_TIMEOUT của rag-api.
    # 1200 = OLLAMA_REQUEST_TIMEOUT của profile mặc định trong .env. Không đọc .env:
    # profile nặng hơn đặt 1800–3600 và khi đó người dùng tự nâng Valve (xem mô tả).
    default = tool_mod.Tools.Valves.model_fields["timeout"].default
    assert default >= 1200
    assert "OLLAMA_REQUEST_TIMEOUT" in tool_mod.Tools.Valves.model_fields["timeout"].description


def test_valve_description_points_to_service_name_not_host_fallback():
    field = tool_mod.Tools.Valves.model_fields["rag_api_url"]
    assert field.default == "http://rag-api:8090"
    assert "rag-agent-platform_yan" in field.description
    assert "http://host.docker.internal:8090" not in field.description
    assert "http://localhost:8090" not in field.description


@pytest.fixture()
def post(monkeypatch):
    calls = []
    state = {"resp": _Resp(200, {"answer": "OK", "sources": []}), "exc": None}

    def fake_post(url, json=None, timeout=None, **kw):
        calls.append({"url": url, "json": json, "timeout": timeout, "headers": kw.get("headers")})
        if state["exc"] is not None:
            raise state["exc"]
        return state["resp"]

    monkeypatch.setattr(tool_mod.requests, "post", fake_post)
    return calls, state


def test_ask_uses_valve_timeout_and_dedupes_sources(post):
    calls, state = post
    state["resp"] = _Resp(200, {"answer": "Trả lời", "sources": [
        {"source_file": "a.md", "module": "auth"},
        {"source_file": "b.md", "module": "billing"},
        {"source_file": "a.md", "module": "auth"},
        {"source_file": None},
    ]})
    t = tool_mod.Tools()
    out = t.ask_internal_docs("q", project="crm")
    assert calls[0]["url"] == "http://rag-api:8090/ask"
    assert calls[0]["timeout"] == t.valves.timeout
    assert calls[0]["json"] == {"question": "q", "project": "crm"}
    assert "**Nguồn:** a.md · b.md" in out  # khử trùng lặp, giữ thứ tự
    assert "**Module:** auth, billing" in out


def test_timeout_message_warns_generation_still_running(post):
    _, state = post
    state["exc"] = requests.exceptions.Timeout("read timeout")
    out = tool_mod.Tools().ask_internal_docs("q")
    assert out.startswith("❌")
    assert "slot" in out and "OLLAMA_REQUEST_TIMEOUT" in out


def test_connection_error_points_to_compose_network(post):
    _, state = post
    state["exc"] = requests.exceptions.ConnectionError("refused")
    out = tool_mod.Tools().ask_internal_docs("q")
    assert "http://rag-api:8090" in out
    assert "rag-agent-platform_yan" in out
    assert "http://localhost:8090" not in out
    assert "http://host.docker.internal:8090" not in out


def test_http_error_reports_status_and_body(post):
    _, state = post
    state["resp"] = _Resp(404, {"detail": "x"}, text='{"detail":"chưa ingest"}')
    out = tool_mod.Tools().ask_internal_docs("q")
    assert "HTTP 404" in out and "chưa ingest" in out


def test_http_error_parts_handles_missing_response():
    assert tool_mod._http_error_parts(requests.exceptions.HTTPError("x")) == (None, "x")


# ── Bearer token (shared contract với rag-api) ───────────────────────────────────

def test_token_valve_defaults_to_empty_and_sends_no_auth_header(post):
    calls, _ = post
    assert tool_mod.Tools.Valves.model_fields["rag_api_token"].default == ""
    tool_mod.Tools().ask_internal_docs("q")
    assert "Authorization" not in (calls[0]["headers"] or {})


def test_token_valve_sends_bearer_header(post):
    calls, _ = post
    t = tool_mod.Tools()
    t.valves.rag_api_token = "  s3cret  "
    t.ask_internal_docs("q")
    assert calls[0]["headers"]["Authorization"] == "Bearer s3cret"


def test_401_points_to_token_valve(post):
    _, state = post
    state["resp"] = _Resp(401, {"detail": "x"}, text='{"detail":"Thiếu hoặc sai Bearer token"}')
    out = tool_mod.Tools().ask_internal_docs("q")
    assert "401" in out and "rag_api_token" in out
