"""Bảo mật + poll nhẹ của SPA agent-api/static/workflow.html.

- Auth UI: mọi request đi qua apiFetch() — thêm `Authorization: Bearer <token>` khi tab đã có
  token (sessionStorage "agentApiToken"); 401 → hộp nhập token → thử lại MỘT lần; Hủy → dừng
  poll, giữ view + banner; nút 🔑 đổi / xóa token. Token không bao giờ nằm trên URL / console.
- M15: CSP meta (không tài nguyên ngoài origin), hook DOMPurify gỡ thuộc tính tự tải trỏ ra
  ngoài (src/srcset/poster/background/href của phần tử không phải link, style url(…)), ảnh
  markdown trỏ ra ngoài thành link chữ (chạy với marked THẬT trong vendor/).
- L5: poll GET /workflow/{id}/status + If-None-Match (304 = không làm gì), chỉ tải bản đầy đủ
  khi tiến độ đổi / mở tab; agent-api cũ (không có /status) → quay về GET đầy đủ.
- L6: Download All / danh sách file chỉ bỏ đúng `_output.md`.

Kịch bản chạy bằng runner node của tests/test_workflow_ui.py (_run_sm): fetch giả, DOM giả.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_workflow_ui import HTML, ROLES, _inline_script, _ok, _rec, _run_sm

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "agent-api" / "static" / "vendor"

_A = _rec("running", project="A", completed_steps=["ba"], step_outputs={"ba": "A out"})
_SUBMIT = "document.getElementById('token-input').value = %s; submitTokenDialog(); 0"


# ── Auth: header Bearer, hộp nhập token, thử lại một lần ─────────────────────────

def test_no_token_sends_no_authorization_header():
    """Server tắt auth (token rỗng) → UI chạy như cũ, không gửi header."""
    res = _run_sm([["track", "wf-1"], ["tick"]], [_ok(_A), _ok(_A)])
    assert res["logs"]["auth"] and set(res["logs"]["auth"]) == {None}


def test_stored_token_is_sent_on_every_request_and_never_in_urls():
    res = _run_sm(
        [["track", "wf-1"], ["tick"], ["await", "loadArtifacts('wf-1')"], ["cancel"]],
        [_ok(_A), _ok(_A), _ok(_A)],
        cancel={"status": 200, "body": {"workflow_id": "wf-1", "status": "running"}},
        session={"agentApiToken": "s3cr3t-tok"}, auth="s3cr3t-tok",
    )
    log = res["fetchLog"]
    assert "POST /workflow/wf-1/cancel" in log and "GET /workflow/wf-1/status" in log
    assert any(u.endswith("/artifacts") for u in log)
    assert res["logs"]["auth"] == ["Bearer s3cr3t-tok"] * len(log)
    assert not [u for u in log if "s3cr3t" in u], "token không được nằm trên URL"


def test_401_prompts_for_token_stores_it_and_retries_once():
    res = _run_sm(
        [["track", "wf-1"],
         ["eval", "[document.getElementById('token-dialog').style.display, "
                  "document.getElementById('token-msg').textContent]"],
         ["eval", _SUBMIT % "'  good-token '"], ["flush"], ["snap"],
         ["eval", "document.getElementById('token-dialog').style.display"]],
        [_ok(_A)], auth="good-token",
    )
    (display, msg), _, s, closed = res["out"][0], res["out"][1], res["out"][2], res["out"][3]
    assert display == "" and "401" in msg and "AGENT_API_TOKEN" in msg
    assert res["fetchLog"][:2] == ["GET /workflow/wf-1", "GET /workflow/wf-1"]
    assert res["logs"]["auth"][:2] == [None, "Bearer good-token"]   # token đã trim
    assert res["logs"]["session"] == {"agentApiToken": "good-token"}
    assert s["project"] == "A" and s["timers"] == [2500] and closed == "none"
    assert not [u for u in res["fetchLog"] if "good-token" in u]


def test_wrong_stored_token_says_rejected_and_concurrent_401s_share_one_prompt():
    res = _run_sm(
        [["track", "wf-1"], ["await", "Promise.race([loadArtifacts('wf-1'), Promise.resolve(0)])"],
         ["eval", "document.getElementById('token-msg').textContent"],
         ["eval", _SUBMIT % "'new-tok'"], ["flush"], ["snap"]],
        [_ok(_A)], session={"agentApiToken": "old-tok"}, auth="new-tok",
    )
    msg, s = res["out"][1], res["out"][3]
    assert "từ chối token hiện tại" in msg
    assert s["project"] == "A"
    # Hai request 401 (poll + artifacts) chờ CÙNG một hộp nhập → mỗi request thử lại đúng một lần.
    assert res["logs"]["auth"].count("Bearer old-tok") == 2
    assert res["logs"]["auth"].count("Bearer new-tok") == len(res["fetchLog"]) - 2


def test_cancelled_prompt_stops_polling_keeps_banner_and_retry_asks_again():
    """Token hết hiệu lực giữa chừng (server đổi token) → 401 ở /status; Hủy → dừng poll, giữ view."""
    res = _run_sm(
        [["track", "wf-1"], ["eval", "window.sessionStorage.store.agentApiToken = 'stale'; 0"], ["tick"],
         ["eval", "document.getElementById('token-dialog').style.display"],
         ["eval", "closeTokenDialog(null); 0"], ["flush"], ["snap"],
         ["hide"], ["show"], ["snap"],
         ["retry"], ["eval", "document.getElementById('token-dialog').style.display"],
         ["eval", _SUBMIT % "'tok'"], ["flush"], ["snap"]],
        [_ok(_A), _ok(_A)], session={"agentApiToken": "tok"}, auth="tok",
    )
    opened, blocked, after_show, reopened, done = (res["out"][i] for i in (1, 3, 4, 5, 7))
    assert opened == ""
    assert blocked["banner"] == "" and "401" in blocked["bannerText"] and "giữ dữ liệu" in blocked["bannerText"]
    assert blocked["timers"] == [] and blocked["poll"] == "none" and blocked["view"] == "block"
    assert blocked["project"] == "A" and blocked["errBox"] == "none"
    assert after_show["fetches"] == blocked["fetches"], "tab hiện lại không được tự poll khi đang chờ token"
    assert reopened == "", "Thử lại ngay → hỏi token lại"
    assert done["banner"] == "none" and done["timers"] == [2500]
    assert res["logs"]["session"] == {"agentApiToken": "tok"}


def test_invalid_token_is_rejected_in_dialog_and_clear_removes_it():
    res = _run_sm(
        [["eval", "openTokenDialog(); 0"],
         ["eval", _SUBMIT % "'có dấu cách'"],
         ["eval", "[document.getElementById('token-err').style.display, "
                  "document.getElementById('token-dialog').style.display]"],
         ["eval", "clearTokenDialog(); 0"], ["flush"],
         ["eval", "document.getElementById('token-dialog').style.display"]],
        session={"agentApiToken": "old"},
    )
    err_display, dlg_display = res["out"][2]
    assert err_display == "" and dlg_display == "", "token không hợp lệ → báo lỗi, hộp vẫn mở"
    assert res["out"][4] == "none"
    assert res["logs"]["session"] == {}, "Xóa token → gỡ khỏi sessionStorage"


def test_token_helpers_survive_blocked_storage():
    res = _run_sm([["eval", "setToken('x'); getToken()"]], noStorage=True)
    assert res["out"] == [""]


def test_every_request_goes_through_apifetch_and_token_never_logged():
    js = _inline_script()
    raw = [m.start() for m in re.finditer(r"(?<![\w.])fetch\((?!\))", js)]   # fetch() trong chú thích không tính
    assert len(raw) == 1, "chỉ apiFetch được gọi fetch() trực tiếp"
    body = re.search(r"async function apiFetch\(.*?\n}\n", js, re.S).group(0)
    assert "fetch(url" in body and "Authorization" in body and "Bearer" in body
    assert re.search(r"if \(res\.status !== 401 \|\| retried\) return res;", body)
    assert "sessionStorage" in js and "localStorage" not in js, "token chỉ sống trong tab (sessionStorage)"
    assert not re.search(r"console\.\w+\([^)]*[Tt]oken", js), "không log token"
    assert not re.search(r"[?&](token|access_token|api_key)=", js), "token không bao giờ đi qua query string"
    html = HTML.read_text(encoding="utf-8")
    dialog = re.search(r'<div id="token-dialog".*?</div>\s*</div>', html, re.S).group(0)
    assert "<form" not in dialog and 'name="' not in dialog
    assert 'type="password"' in dialog and 'autocomplete="off"' in dialog
    assert 'id="token-btn"' in html and "openTokenDialog()" in html


# ── M15: CSP + chặn tài nguyên ngoài ───────────────────────────────────────────

def _csp() -> str:
    html = HTML.read_text(encoding="utf-8")
    m = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html)
    assert m, "thiếu CSP meta"
    assert m.start() < html.index("<script"), "CSP phải đứng trước mọi <script>"
    return m.group(1)


def test_csp_meta_blocks_remote_resources_but_allows_vendor_and_blob_downloads():
    d = {}
    for part in _csp().split(";"):
        name, *sources = part.split()
        d[name] = sources
    assert d["default-src"] == ["'self'"]
    assert d["img-src"] == ["'self'", "data:", "blob:"]
    assert d["connect-src"] == ["'self'"] and d["object-src"] == ["'none'"] and d["base-uri"] == ["'none'"]
    assert set(d["script-src"]) == {"'self'", "'unsafe-inline'"}
    assert "'unsafe-eval'" not in _csp()
    for directive, sources in d.items():
        assert not [s for s in sources if s in ("*", "https:", "http:") or "://" in s], f"{directive} mở ra ngoài"
    # Vendor (marked/DOMPurify/hljs/JSZip + CSS) đều cùng origin dưới /ui/static/vendor/.
    html = HTML.read_text(encoding="utf-8")
    assert all(s.startswith("/ui/static/vendor/") for s in re.findall(r'<script\b[^>]*\bsrc="([^"]+)"', html))
    assert "s.src = '/ui/static/vendor/jszip-" in html


_HOOK_RUNNER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const el = () => ({ addEventListener() {}, style: {}, value: '' });
const hooks = [];
const ctx = { window: { location: { search: '', href: 'http://agent.test:8091/ui?id=x' }, addEventListener() {} },
  URL, URLSearchParams, console: { warn() {} }, document: { getElementById: el, addEventListener() {} },
  DOMPurify: { addHook(n, f) { hooks.push(n); }, sanitize: h => h } };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);   // marked THẬT (vendor)
vm.runInContext(src, ctx);
function node(tag, attrs) {
  const a = { ...attrs };
  return { nodeName: tag.toUpperCase(), a,
    getAttribute(k) { return k in a ? a[k] : null; }, hasAttribute(k) { return k in a; },
    removeAttribute(k) { delete a[k]; }, setAttribute(k, v) { a[k] = String(v); } };
}
process.stdout.write(JSON.stringify({
  hooks,
  nodes: input.nodes.map(([t, attrs]) => { const n = node(t, attrs); ctx.stripRemoteResources(n); return n.a; }),
  local: input.urls.map(u => ctx.isLocalResourceUrl(u)),
  md: input.md.map(s => ctx.renderMarkdown(s)),
}));
"""


def _run_hook(payload: dict) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("không có node trên PATH")
    marked = next(VENDOR.glob("marked-*.min.js"))
    proc = subprocess.run([node, "-e", _HOOK_RUNNER, str(HTML), str(marked)], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


_EVIL = "https://evil.example/x.png?leak=secret"


def test_dompurify_hook_strips_remote_auto_loading_attributes():
    nodes = [
        ["img", {"src": _EVIL, "alt": "a"}],
        ["img", {"src": "/ui/static/ok.png", "srcset": "https://evil.example/a.png 2x"}],
        ["img", {"src": "data:image/png;base64,AAAA"}],
        ["img", {"src": "//evil.example/p.png"}],
        ["video", {"poster": _EVIL, "src": "http://agent.test:8091/v.mp4"}],
        ["source", {"src": _EVIL}],
        ["audio", {"src": "http://agent.test:9999/a.mp3"}],   # khác cổng = khác origin
        ["image", {"href": _EVIL}],                             # SVG <image href>
        ["image", {"xlink:href": _EVIL}],
        ["table", {"background": _EVIL}],
        ["div", {"style": "background:url(https://evil.example/b.png)"}],
        ["span", {"style": "color: red"}],
        ["a", {"href": "https://docs.example/page"}],
        ["a", {"href": "/ui?id=1"}],
        ["img", {"src": "javascript:alert(1)"}],
    ]
    out = _run_hook({"nodes": nodes, "urls": [], "md": []})
    assert out["hooks"] == ["afterSanitizeAttributes"]
    got = out["nodes"]
    assert got[0] == {"alt": "a"}
    assert got[1] == {"src": "/ui/static/ok.png"}
    assert got[2] == {"src": "data:image/png;base64,AAAA"}
    assert got[3] == {} and got[5] == {} and got[6] == {} and got[7] == {} and got[8] == {} and got[9] == {}
    assert got[4] == {"src": "http://agent.test:8091/v.mp4"}
    assert got[10] == {} and got[11] == {"style": "color: red"}
    # Link chỉ mở khi người dùng bấm → giữ href, ngoài origin thì không gửi Referer/opener.
    assert got[12] == {"href": "https://docs.example/page", "rel": "noopener noreferrer nofollow"}
    assert got[13] == {"href": "/ui?id=1"}
    assert got[14] == {}


def test_markdown_images_to_remote_hosts_become_plain_links():
    out = _run_hook({"nodes": [], "urls": [], "md": [
        f"![sơ đồ & luồng]({_EVIL})",
        "![local](/ui/static/x.png)",
        "![inline](data:image/png;base64,AAAA)",
    ]})
    remote, local, inline = out["md"]
    assert "<img" not in remote
    assert re.search(r'<a href="https://evil\.example/x\.png\?leak=secret" class="md-ext-img" '
                     r'rel="noopener noreferrer nofollow"[^>]*>🖼 sơ đồ &amp; luồng</a>', remote), remote
    assert '<img src="/ui/static/x.png" alt="local">' in local
    assert '<img src="data:image/png;base64,AAAA"' in inline


def test_missing_addhook_falls_back_to_escaped_text():
    from test_workflow_ui import _run_js

    out = _run_js({"libs": {"marked": "ok", "DOMPurify": "nohook"}, "render": ["<img src=x> hi"]})
    assert '<pre class="md-fallback">' in out["render"][0] and "<img" not in out["render"][0]
    assert not [c for c in out["calls"] if c[0] == "sanitize"]


# ── L5: poll /status + ETag ────────────────────────────────────────────────────

def test_status_poll_uses_etag_and_skips_full_record_when_nothing_changed():
    res = _run_sm([["track", "wf-1"], ["tick"], ["tick"], ["tick"], ["snap"]], [_ok(_A)] * 4)
    log, inm = res["fetchLog"], res["logs"]["inm"]
    polls = [(u, i) for u, i in zip(log, inm) if not u.endswith("/artifacts")]
    assert polls[0] == ("GET /workflow/wf-1", None)
    assert [u for u, _ in polls[1:]] == ["GET /workflow/wf-1/status"] * 3, "không tải lại bản đầy đủ"
    assert polls[1][1] is None and polls[2][1] and polls[2][1] == polls[3][1], "If-None-Match = ETag lần trước"
    s = res["out"][0]
    assert s["timers"] == [2500] and s["project"] == "A" and "A out" in s["body"]


def test_status_progress_change_fetches_full_record_once():
    nxt = _rec("running", project="A", completed_steps=["ba", "pm"], step_outputs={"ba": "A out", "pm": "PM out"})
    res = _run_sm([["track", "wf-1"], ["tick"], ["tick"], ["tab", "pm"], ["snap"]], [_ok(_A), _ok(_A), _ok(nxt)])
    log = [u for u in res["fetchLog"] if not u.endswith("/artifacts")]
    assert log == ["GET /workflow/wf-1", "GET /workflow/wf-1/status", "GET /workflow/wf-1/status",
                   "GET /workflow/wf-1"]
    assert "PM out" in res["out"][0]["body"]


def test_old_server_without_status_endpoint_falls_back_to_full_record():
    res = _run_sm([["track", "wf-1"], ["tick"], ["tick"], ["snap"]], [_ok(_A)] * 3, noStatus=True)
    log = [u for u in res["fetchLog"] if not u.endswith("/artifacts")]
    # Một lần thử /status (404) → nhớ là server cũ → từ đó chỉ GET đầy đủ.
    assert log == ["GET /workflow/wf-1", "GET /workflow/wf-1/status", "GET /workflow/wf-1", "GET /workflow/wf-1"]
    assert res["out"][0]["timers"] == [2500] and res["out"][0]["errBox"] == "none"


def test_status_merge_keeps_outputs_but_takes_state_from_status():
    res = _run_sm([["eval", """JSON.stringify(mergeStatus(
        { workflow_id: 'w', project: 'P', step_outputs: { ba: 'x' }, artifacts: { fe: [] }, queue_position: 3,
          status: 'pending', cancel_requested: false },
        { status: 'running', cancel_requested: true, step_outputs: { ba: 'IGNORED' } }))"""],
        ["eval", "[progressSig(null), progressSig({ status: 'running', completed_steps: ['ba'], failed_steps: 5 })]"]])
    merged = json.loads(res["out"][0])
    assert merged == {"status": "running", "cancel_requested": True, "step_outputs": {"ba": "x"},
                      "artifacts": {"fe": []}, "workflow_id": "w", "project": "P"}
    assert res["out"][1] == ["", "running|ba|5||"]


def test_hidden_tab_backs_off_and_terminal_state_stops_status_polling():
    done = _rec("completed", project="A", completed_steps=ROLES, step_outputs={r: "x" for r in ROLES},
                completed_at="2026-11-13T11:00:00+00:00")
    res = _run_sm([["track", "wf-1"], ["hide"], ["tick"], ["snap"], ["show"], ["snap"]], [_ok(_A), _ok(done)])
    hidden, shown = res["out"]
    assert hidden["fetches"] == 1 and hidden["timers"] == []
    assert shown["timers"] == [] and shown["pill"] == "badge badge-completed"
    assert [u for u in res["fetchLog"] if not u.endswith("/artifacts")] == [
        "GET /workflow/wf-1", "GET /workflow/wf-1/status", "GET /workflow/wf-1"]


# ── L6: chỉ bỏ _output.md ──────────────────────────────────────────────────────

_FILES = [{"filename": n, "size": 1} for n in ("_output.md", "__init__.py", "pages/_app.tsx", "a.ts", "x/_output.md")]


def test_role_files_drop_only_the_raw_output_markdown():
    res = _run_sm([["eval", f"artifactsCache = {{ be: {json.dumps(_FILES)} }}; "
                            "roleArtifactFiles('be').map(f => f.filename)"]])
    assert res["out"][0] == ["__init__.py", "pages/_app.tsx", "a.ts", "x/_output.md"]
    assert "startsWith('_')" not in _inline_script()


def test_download_all_zips_underscore_files_and_single_download_uses_auth():
    res = _run_sm(
        [["track", "wf-1"], ["eval", f"artifactsCache = {{ be: {json.dumps(_FILES[:3])} }}; 0"],
         ["await", "downloadRoleZip('be')"], ["await", "downloadArtifact('be', 'pages/_app.tsx')"]],
        [_ok(_A)] + [_ok({"path": "p", "language": "py", "content": "C"})] * 2,
        session={"agentApiToken": "t"}, auth="t",
    )
    zipped = sorted(z[1] for z in res["logs"]["zip"] if z[0] == "file")
    assert zipped == ["be/__init__.py", "be/pages/_app.tsx"]
    assert "GET /workflow/wf-1/artifacts/be/pages%2F_app.tsx?download=1" in res["fetchLog"]
    assert set(res["logs"]["auth"]) == {"Bearer t"}
    clicks = res["logs"]["clicks"]
    assert [c["download"] for c in clicks] == ["be-artifacts.zip", "_app.tsx"]
    assert all(c["attached"] and c["revokedBefore"] == 0 for c in clicks)
