FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# R5a: không cài curl (apt-get) — healthcheck trong docker-compose.yml dùng python của image.
# Bản vá OS đến từ base image: rebuild định kỳ với `--pull` để lấy python:3.12-slim mới,
# vd. `docker compose build --pull agent-api && docker compose up -d agent-api`.

# L8: user không phải root (uid/gid cố định 10001 — khớp chown thư mục bind-mount trên host,
# xem README / docker-compose.yml). Không có shell đăng nhập, home riêng cho cache của thư viện.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app \
       --shell /usr/sbin/nologin app

# L8: cài tái lập được — requirements.lock (uv pip compile --generate-hashes, Python 3.12 /
# linux x86_64) ghim MỌI gói kể cả phụ thuộc bắc cầu kèm sha256; --require-hashes từ chối gói
# không khớp hash. requirements.txt vẫn là nguồn khai báo (cận trên/dưới) — sửa nó rồi tạo lại lock:
#   uv pip compile requirements.txt --generate-hashes --python-version 3.12 \
#     --python-platform x86_64-unknown-linux-gnu -o requirements.lock
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# Mã nguồn thuộc root, chỉ đọc với user app. Chỉ /data/memory và /data/artifacts (MEMORY_DIR /
# ARTIFACT_DIR / WORKFLOW_DB_PATH) cần ghi — tạo sẵn và giao cho app để volume có tên / chạy
# không mount vẫn ghi được. Bind mount ./data/... từ host sẽ CHE thư mục này → quyền ghi do
# chủ sở hữu thư mục trên host quyết định (chown 10001:10001, xem README).
COPY . .
RUN mkdir -p /data/memory /data/artifacts \
    && chown -R app:app /data

USER 10001:10001

EXPOSE 8091

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8091"]
