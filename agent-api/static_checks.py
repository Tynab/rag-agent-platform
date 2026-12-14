"""
static_checks.py — Kiểm tra tĩnh OFFLINE cho artifact do coding agent sinh ra (M14)
==================================================================================

Không gọi công cụ ngoài (không hadolint/kubeval/bandit) — chỉ stdlib + PyYAML (dependency
có sẵn của langchain-core; vắng thì bỏ qua kiểm tra YAML).

Kiểm tra
--------
    json-parse          .json (tsconfig/jsconfig/.eslintrc/devcontainer: bỏ comment trước khi parse)
    yaml-parse          .yml/.yaml (bỏ qua Helm template chứa "{{")
    python-syntax       .py — ast.parse
    pipe-to-shell       curl/wget ... | sh|bash (Dockerfile, script, CI)
    latest-tag          image ":latest" (Dockerfile FROM, K8s/compose image:)
    untagged-image      Dockerfile FROM không có tag/digest (trừ scratch / ARG)
    privileged          privileged: true / allowPrivilegeEscalation: true / hostNetwork: true
    hardcoded-secret    password/secret/token/api_key = "<literal>" (bỏ placeholder ${...}, <...>,
                        changeme, example...), AWS access key, private key PEM

Kết quả: list[Finding] → ``findings_section(findings)`` tạo section "## ⚠️ Static checks"
gắn vào output role; ``[f.as_dict() ...]`` lưu vào workflow record (record.static_checks).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass

try:
    import yaml as _yaml
except ImportError:  # pragma: no cover — PyYAML là dependency của langchain-core
    _yaml = None

STATIC_CHECKS_HEADER = "\n## ⚠️ Static checks\n"
# Số finding tối đa liệt kê trong output role (record vẫn lưu đủ tới _MAX_FINDINGS).
_MAX_LISTED = 20
_MAX_FINDINGS = 100


@dataclass
class Finding:
    file: str
    check: str
    severity: str  # "error" | "warning"
    message: str
    line: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


_JSONC_NAMES = ("tsconfig", "jsconfig", ".eslintrc", "devcontainer", ".babelrc", "settings.json")
_PIPE_SHELL_RE = re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", re.IGNORECASE)
_LATEST_RE = re.compile(r"^\s*(?:-\s*)?(?:image:\s*|FROM\s+(?:--\S+\s+)*)['\"]?[\w./:@-]+:latest\b", re.IGNORECASE)
_FROM_RE = re.compile(r"^\s*FROM\s+(?:--\S+\s+)*(?P<image>\S+)", re.IGNORECASE)
_PRIV_RE = re.compile(r"^\s*(?:-\s*)?(privileged|allowPrivilegeEscalation|hostNetwork|hostPID)\s*:\s*true\b")
_SECRET_RE = re.compile(
    r"(?P<key>[\w.-]*(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|private[_-]?key|token)[\w.-]*)"
    r"[\"']?\s*[:=]\s*[\"'](?P<val>[^\"'\s]{6,})[\"']",
    re.IGNORECASE,
)
_SECRET_BARE_RE = re.compile(
    r"^\s*(?:export\s+)?(?P<key>[A-Z0-9_]*(?:PASSWORD|PASSWD|SECRET|API_KEY|ACCESS_KEY|TOKEN)[A-Z0-9_]*)"
    r"\s*[:=]\s*(?P<val>[^\s\"'$#{<]{6,})\s*$",
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_PEM_RE = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")
_PLACEHOLDER_RE = re.compile(
    r"^(?:\$\{?|\{\{|<|%|\*+$)|changeme|change[_-]?me|example|your[_-]|placeholder|dummy|xxx|redacted|"
    r"secretkeyref|process\.env|os\.environ|getenv|config\.|settings\.",
    re.IGNORECASE,
)


def _basename(filename: str) -> str:
    return filename.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _kind(filename: str, language: str) -> str:
    name = _basename(filename)
    lang = (language or "").strip().lower().split(" ")[0]
    if name == "dockerfile" or name.startswith("dockerfile.") or name.endswith(".dockerfile") or lang in (
        "dockerfile", "docker",
    ):
        return "dockerfile"
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    if ext == "json" or lang == "json":
        return "json"
    if ext in ("yml", "yaml") or lang in ("yaml", "yml"):
        return "yaml"
    if ext == "py" or lang in ("python", "py"):
        return "python"
    if ext in ("sh", "bash") or lang in ("bash", "sh", "shell"):
        return "shell"
    return "other"


def _strip_json_comments(text: str) -> str:
    """Bỏ // và /* */ ngoài chuỗi + dấu phẩy thừa trước } ] (đủ cho tsconfig kiểu JSONC)."""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j == -1 else j + 2
        else:
            out.append(ch)
            i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _check_json(filename: str, content: str) -> list[Finding]:
    text = content
    if any(k in _basename(filename) for k in _JSONC_NAMES):
        text = _strip_json_comments(content)
    try:
        json.loads(text)
    except ValueError as exc:
        line = getattr(exc, "lineno", None)
        return [Finding(filename, "json-parse", "error", f"Invalid JSON: {exc}", line)]
    return []


def _check_yaml(filename: str, content: str) -> list[Finding]:
    if _yaml is None or "{{" in content:
        return []
    try:
        list(_yaml.safe_load_all(content))
    except _yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = mark.line + 1 if mark is not None else None
        msg = " ".join(str(exc).split())[:200]
        return [Finding(filename, "yaml-parse", "error", f"Invalid YAML: {msg}", line)]
    return []


def _check_python(filename: str, content: str) -> list[Finding]:
    try:
        ast.parse(content, filename=filename)
    except SyntaxError as exc:
        return [Finding(filename, "python-syntax", "error", f"SyntaxError: {exc.msg}", exc.lineno)]
    except ValueError as exc:  # null byte...
        return [Finding(filename, "python-syntax", "error", f"Cannot parse: {exc}", None)]
    return []


def _is_placeholder(value: str) -> bool:
    return bool(_PLACEHOLDER_RE.search(value))


def _check_patterns(filename: str, content: str, kind: str) -> list[Finding]:
    findings: list[Finding] = []
    infra = kind in ("dockerfile", "yaml", "shell")
    for idx, line in enumerate(content.splitlines(), start=1):
        if _PIPE_SHELL_RE.search(line):
            findings.append(Finding(filename, "pipe-to-shell", "warning",
                                    "Downloads a script and pipes it to a shell (curl|sh) — pin and verify instead", idx))
        if infra and _LATEST_RE.search(line):
            findings.append(Finding(filename, "latest-tag", "warning",
                                    "Image uses the mutable ':latest' tag — pin a version or digest", idx))
        if kind == "dockerfile":
            m = _FROM_RE.match(line)
            if m:
                image = m.group("image")
                if (image.lower() != "scratch" and "$" not in image and ":" not in image.rsplit("/", 1)[-1]
                        and "@" not in image):
                    findings.append(Finding(filename, "untagged-image", "warning",
                                            f"Base image '{image}' has no tag (implicitly :latest)", idx))
        if infra and _PRIV_RE.search(line):
            findings.append(Finding(filename, "privileged", "warning",
                                    f"Insecure setting: {line.strip()[:80]}", idx))
        if _AWS_KEY_RE.search(line):
            findings.append(Finding(filename, "hardcoded-secret", "error", "Looks like an AWS access key id", idx))
        if _PEM_RE.search(line):
            findings.append(Finding(filename, "hardcoded-secret", "error", "Private key material in file", idx))
        for regex in (_SECRET_RE, _SECRET_BARE_RE):
            sm = regex.search(line)
            if sm and not _is_placeholder(sm.group("val")) and not _is_placeholder(line):
                findings.append(Finding(filename, "hardcoded-secret", "error",
                                        f"Hard-coded credential in '{sm.group('key')[:40]}'", idx))
                break
    return findings


def check_file(filename: str, language: str, content: str) -> list[Finding]:
    """Chạy mọi kiểm tra phù hợp với loại file; không bao giờ raise."""
    try:
        kind = _kind(filename, language)
        findings: list[Finding] = []
        if kind == "json":
            findings += _check_json(filename, content)
        elif kind == "yaml":
            findings += _check_yaml(filename, content)
        elif kind == "python":
            findings += _check_python(filename, content)
        findings += _check_patterns(filename, content, kind)
        return findings
    except Exception as exc:  # noqa: BLE001 — static check không được làm hỏng bước
        return [Finding(filename, "checker-error", "warning", f"Static checker failed: {exc}")]


def check_files(files: list[tuple[str, str, str]]) -> list[Finding]:
    """Kiểm tra danh sách (filename, language, content); giữ tối đa _MAX_FINDINGS finding."""
    out: list[Finding] = []
    for filename, language, content in files:
        out.extend(check_file(filename, language, content))
        if len(out) >= _MAX_FINDINGS:
            break
    return out[:_MAX_FINDINGS]


def _md(text: str, max_chars: int = 160) -> str:
    flat = " ".join(str(text).split()).replace("`", "'")
    flat = re.sub(r"#+\s*FILE:", "FILE:", flat, flags=re.IGNORECASE)
    return flat if len(flat) <= max_chars else flat[: max_chars - 1] + "…"


def findings_section(findings: list[Finding]) -> str:
    """Section "## ⚠️ Static checks" liệt kê finding (rỗng nếu không có finding)."""
    if not findings:
        return ""
    lines = [
        "Offline static checks on the generated files (no external tools). Review before use:",
        "",
    ]
    for f in findings[:_MAX_LISTED]:
        loc = f":{f.line}" if f.line else ""
        lines.append(f"- [{f.severity}] `{_md(f.file, 120)}{loc}` — {f.check}: {_md(f.message)}")
    if len(findings) > _MAX_LISTED:
        lines.append(f"- … +{len(findings) - _MAX_LISTED} more (see workflow record)")
    return STATIC_CHECKS_HEADER + "\n".join(lines) + "\n"
