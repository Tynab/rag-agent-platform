"""L8: image agent-api / rag-api chạy user không phải root, build context tối thiểu và cài
dependency tái lập được (requirements.lock có hash + pip --require-hashes).

Kiểm tra tĩnh (không cần docker): đọc Dockerfile / .dockerignore / requirements.lock.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVICES = ["agent-api", "rag-api"]


def _instructions(svc: str) -> list[tuple[str, str]]:
    """[(LỆNH, đối số)] của Dockerfile — gộp dòng nối bằng "\\", bỏ chú thích."""
    text = (ROOT / svc / "Dockerfile").read_text(encoding="utf-8")
    text = re.sub(r"\\\n", " ", "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#")))
    out = []
    for line in text.splitlines():
        if line.strip():
            cmd, _, arg = line.strip().partition(" ")
            out.append((cmd.upper(), " ".join(arg.split())))
    return out


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@pytest.mark.parametrize("svc", SERVICES)
def test_image_runs_as_fixed_non_root_user(svc):
    ins = _instructions(svc)
    users = [arg for cmd, arg in ins if cmd == "USER"]
    assert users, f"{svc}: thiếu USER — container chạy bằng root"
    assert users[-1] == "10001:10001", f"{svc}: USER cuối phải là uid:gid 10001 (số, không phải tên)"
    runs = " ".join(arg for cmd, arg in ins if cmd == "RUN")
    assert "useradd --system --uid 10001" in runs and "groupadd --system --gid 10001" in runs
    # USER đặt SAU mọi RUN/COPY (cài gói, chown cần root) và trước CMD.
    idx = [i for i, (cmd, _) in enumerate(ins) if cmd == "USER"][-1]
    assert all(cmd not in ("RUN", "COPY", "ADD") for cmd, _ in ins[idx + 1:])
    assert ins[-1][0] == "CMD"


def test_agent_api_data_dirs_are_writable_by_app_user():
    ins = _instructions("agent-api")
    runs = [arg for cmd, arg in ins if cmd == "RUN"]
    assert any("mkdir -p /data/memory /data/artifacts" in r and "chown -R app:app /data" in r for r in runs)
    # Không chown cả /app (mã nguồn giữ thuộc root, chỉ đọc).
    assert not [r for r in runs if re.search(r"chown\b.*\s/app\b", r)]


@pytest.mark.parametrize("svc", SERVICES)
def test_install_uses_hashed_lock_file(svc):
    ins = _instructions(svc)
    runs = [arg for cmd, arg in ins if cmd == "RUN" and "pip install" in arg]
    assert runs == ["pip install --no-cache-dir --require-hashes -r requirements.lock"], runs
    copies = [arg for cmd, arg in ins if cmd == "COPY"]
    assert copies[0] == "requirements.lock .", "lock phải được COPY riêng trước mã nguồn (cache layer)"
    assert not [r for r in (arg for cmd, arg in ins if cmd == "RUN") if "--upgrade pip" in r], "pip không ghim hash"


@pytest.mark.parametrize("svc", SERVICES)
def test_lock_pins_every_package_with_hashes_and_matches_requirements(svc):
    lock = (ROOT / svc / "requirements.lock").read_text(encoding="utf-8")
    entries = re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+?)(?: \\|$)((?:\n\s+--hash=sha256:[0-9a-f]{64}(?: \\)?)*)",
                         lock, re.M)
    assert len(entries) > 10
    no_hash = [n for n, _, hashes in entries if "--hash=sha256:" not in hashes]
    assert not no_hash, f"{svc}: gói không có hash: {no_hash}"
    pinned = {_canon(n) for n, _, _ in entries}
    # Mỗi dòng phụ thuộc trực tiếp (không phải chú thích) đều phải có trong lock — thêm gói vào
    # requirements.txt mà quên tạo lại lock thì test này báo.
    req = (ROOT / svc / "requirements.txt").read_text(encoding="utf-8")
    names = [_canon(m.group(1)) for line in req.splitlines()
             if (m := re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line.split("#", 1)[0]))]
    missing = sorted(n for n in names if n not in pinned)
    assert not missing, (f"{svc}: requirements.txt có gói chưa nằm trong requirements.lock: {missing} — tạo lại lock "
                         f"(lệnh ở đầu {svc}/requirements.lock)")


@pytest.mark.parametrize("svc", SERVICES)
def test_lock_targets_the_image_python_version(svc):
    base = next(arg for cmd, arg in _instructions(svc) if cmd == "FROM")
    ver = re.match(r"python:(\d+\.\d+)-slim", base).group(1)
    header = (ROOT / svc / "requirements.lock").read_text(encoding="utf-8")[:400]
    assert f"--python-version {ver}" in header, f"{svc}: lock phải compile cho Python {ver} của image ({base})"
    assert "--generate-hashes" in header and "--python-platform x86_64-unknown-linux-gnu" in header


@pytest.mark.parametrize("svc", SERVICES)
def test_dockerignore_keeps_secrets_tests_and_caches_out_of_the_image(svc):
    lines = {ln.strip() for ln in (ROOT / svc / ".dockerignore").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")}
    for entry in ("__pycache__/", "*.pyc", "tests/", ".git/", ".env", ".env.*", "data/"):
        assert entry in lines, f"{svc}/.dockerignore thiếu {entry}"
    # Không được loại file mà image cần.
    for needed in ("requirements.lock", "static/", "*.py", "static", "vendor/"):
        assert needed not in lines


def test_compose_healthchecks_still_use_the_image_python():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for port in ("8090", "8091"):
        assert re.search(rf"\"CMD\", \"python\", \"-c\", \"import urllib\.request;.*127\.0\.0\.1:{port}/health", compose)
