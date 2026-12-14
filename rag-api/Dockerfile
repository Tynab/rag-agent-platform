FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# R5a: không còn lớp apt-get (trước đây chỉ để cài curl cho healthcheck và chạy
# `apt-get upgrade`). Healthcheck trong docker-compose.yml dùng python của image.
# Bản vá OS đến từ base image: rebuild định kỳ với `--pull` để lấy python:3.11-slim mới,
# vd. `docker compose build --pull rag-api && docker compose up -d rag-api`.

# L8: user không phải root (uid/gid cố định 10001). rag-api chỉ ĐỌC /data/raw (bind mount
# ./data/raw) — file trên host cần quyền đọc cho "others" (mặc định 644/755 là đủ).
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app \
       --shell /usr/sbin/nologin app

# L8: cài tái lập được — requirements.lock (uv pip compile --generate-hashes, Python 3.11 /
# linux x86_64) ghim MỌI gói kể cả phụ thuộc bắc cầu kèm sha256; --require-hashes từ chối gói
# không khớp hash. Không `pip install --upgrade pip` (bản pip không ghim hash) — pip của base image
# đủ dùng. requirements.txt vẫn là nguồn khai báo — sửa nó rồi tạo lại lock:
#   uv pip compile requirements.txt --generate-hashes --python-version 3.11 \
#     --python-platform x86_64-unknown-linux-gnu -o requirements.lock
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# Mã nguồn thuộc root, user app chỉ đọc.
COPY . .

USER 10001:10001

EXPOSE 8090

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8090"]
