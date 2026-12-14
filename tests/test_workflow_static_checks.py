"""M14 — static check offline cho artifact + checklist "✅ Done" dựa trên file thật + nội dung."""

import pytest

static_checks = pytest.importorskip("static_checks")
task_tracking = pytest.importorskip("task_tracking")
workflow = pytest.importorskip("workflow")


def _checks(filename, content, language="text"):
    return {f.check for f in static_checks.check_file(filename, language, content)}


def test_json_parse_error_and_jsonc_tolerated():
    assert _checks("package.json", '{"name": "x",}') == {"json-parse"}
    assert _checks("package.json", '{"name": "x"}') == set()
    # tsconfig cho phép comment (JSONC) → không báo lỗi.
    assert _checks("tsconfig.json", '{\n  // comment\n  "compilerOptions": {}\n}') == set()


def test_yaml_and_python_syntax():
    yaml = pytest.importorskip("yaml")  # PyYAML (dependency của langchain-core)
    assert yaml is not None
    assert _checks("k8s/deploy.yaml", "a: [1, 2\nb: c") == {"yaml-parse"}
    assert _checks("k8s/deploy.yaml", "apiVersion: v1\nkind: Service\n") == set()
    assert _checks("app/main.py", "def f(:\n  pass") == {"python-syntax"}
    assert _checks("app/main.py", "def f():\n    return 1\n") == set()


@pytest.mark.parametrize(
    "filename, content, check",
    [
        ("Dockerfile", "FROM node:latest\nRUN echo hi\n", "latest-tag"),
        ("Dockerfile", "FROM node\n", "untagged-image"),
        ("scripts/setup.sh", "curl -fsSL https://get.example.sh | sh\n", "pipe-to-shell"),
        ("k8s/pod.yaml", "spec:\n  containers:\n  - name: a\n    securityContext:\n      privileged: true\n", "privileged"),
        (".github/workflows/ci.yml", "jobs:\n  b:\n    steps:\n    - run: wget -qO- http://x/i | bash\n", "pipe-to-shell"),
        ("src/config.ts", 'const dbPassword = "hunter2secret";\n', "hardcoded-secret"),
        ("deploy/.env.prod", "API_KEY=abcd1234efgh\n", "hardcoded-secret"),
    ],
)
def test_risk_patterns(filename, content, check):
    assert check in _checks(filename, content)


def test_placeholders_are_not_secrets():
    assert "hardcoded-secret" not in _checks("src/config.ts", "const password = process.env.DB_PASSWORD;\n")
    assert "hardcoded-secret" not in _checks("deploy/.env.example", "API_KEY=${API_KEY}\n")
    assert "hardcoded-secret" not in _checks("k8s/s.yaml", 'password: "changeme123"\n')


def test_findings_section_format():
    findings = static_checks.check_files([("Dockerfile", "dockerfile", "FROM node:latest\n")])
    section = static_checks.findings_section(findings)
    assert section.startswith(static_checks.STATIC_CHECKS_HEADER)
    assert "## ⚠️ Static checks" in section and "`Dockerfile:1`" in section
    assert static_checks.findings_section([]) == ""
    assert findings[0].as_dict()["check"] == "latest-tag"


def test_multi_turn_output_has_static_checks_section_and_record_meta(monkeypatch):
    resilience = pytest.importorskip("resilience")
    plan = [{"filename": "Dockerfile", "description": "container image", "language": "dockerfile"}]
    monkeypatch.setattr(workflow, "_plan_code_files", lambda *a, **k: [dict(p) for p in plan])
    monkeypatch.setattr(workflow, "_generate_one_file", lambda *a, **k: "FROM node:latest\nCMD [\"node\"]\n")
    with resilience.use_run(resilience.RunContext("r")), resilience.step_scope("devsecops", "m") as scope:
        out = workflow._generate_artifacts_multi_turn(
            "devsecops", workflow.AGENTS["devsecops"], "http://x", "ctx", "Build", ["docker"], "",
        )
    assert "## ⚠️ Static checks" in out
    assert scope.extra["static_checks"][0]["check"] == "latest-tag"
    summary = out[out.index(task_tracking.SUMMARY_HEADER):]
    assert "Static checks" in summary.split("### FILE:")[0]


# ── Checklist: Done chỉ khi file sinh thành công + bằng chứng trong nội dung ──


TASK = {"id": "BE-02", "task": "Implement POST /api/auth/login endpoint", "priority": "P1"}
LOGIN = {"filename": "src/auth/login.controller.ts", "description": "auth login endpoint", "language": "ts"}


def _status(contents):
    res = task_tracking.build_task_checklist([TASK], [LOGIN], contents)
    return res.rows[0]["status"], res.markdown


def test_checklist_done_requires_content_evidence():
    status, md = _status({LOGIN["filename"]: "@Post('/api/auth/login') login() { /* endpoint */ }"})
    assert status == task_tracking.STATUS_DONE and "✅ Done" in md
    # Kế hoạch khớp nhưng nội dung là stub không liên quan → không được "Done".
    status, _ = _status({LOGIN["filename"]: "export {};"})
    assert status == task_tracking.STATUS_PARTIAL


def test_checklist_missing_when_no_file_generated():
    res = task_tracking.build_task_checklist([TASK], [], {})
    assert res.rows[0]["status"] == task_tracking.STATUS_MISSING


def test_content_evidence_threshold():
    assert task_tracking.content_evidence(TASK, ["router.post('/api/auth/login')"])
    assert not task_tracking.content_evidence(TASK, ["console.log('hello')"])


def test_keyword_coverage_logic_is_not_duplicated_in_workflow():
    # L10: một nguồn duy nhất (task_tracking); workflow chỉ re-export.
    assert workflow.find_uncovered_tasks is task_tracking.find_uncovered_tasks
    src = (workflow.__file__ and open(workflow.__file__, encoding="utf-8").read())
    assert "❌ Deferred" not in src
