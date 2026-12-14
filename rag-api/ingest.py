"""
ingest.py — Pipeline nạp tài liệu vào Qdrant và Neo4j cho rag-agent-platform
=========================================================================

Mô tả
-----
Module xử lý toàn bộ quy trình ingest: tải tài liệu từ disk, chia thành
các chunk nhỏ, embed bằng Ollama, upsert vào Qdrant và tùy chọn lưu đồ thị
quan hệ vào Neo4j.

Quy trình xử lý chi tiết
-------------------------
    load_documents()
        Tải tất cả file trong thư mục project song song bằng ThreadPoolExecutor.
        Hỗ trợ các định dạng: .md .txt .pdf .docx .csv .json .jsonl .yaml .yml
        .xml .html .py .js .ts .go .rs .java .cs .sh .sql .log

    split_documents()
        Chia tài liệu thành chunk theo loại file (M3):
        - Markdown: tách theo heading (#..######, bỏ qua heading trong code fence) trước,
          rồi mới cắt theo độ dài; breadcrumb "file › H1 › H2" lưu ở payload `section`.
        - Code (.py .js .jsx .ts .tsx .java .go .rs .cs): RecursiveCharacterTextSplitter
          .from_language (tách theo class/def/function); .sql/.sh dùng splitter mặc định
          vì langchain chưa hỗ trợ.
        - PDF: gộp mọi trang của một file rồi mới cắt (chunk không còn bị cắt cụt ở biên
          trang), payload giữ `page_start`/`page_end` (đánh số từ 1) để trích dẫn.
        Văn bản được EMBED (dense + sparse) = breadcrumb + "\n\n" + chunk; payload
        `page_content` vẫn là chunk nguyên văn. Kích thước chunk/overlap: CHUNK_SIZE /
        CHUNK_OVERLAP, đơn vị theo CHUNK_LENGTH_UNIT (chars mặc định | tokens ước lượng).

    _run_async_pipeline()
        Pipeline bất đồng bộ sử dụng asyncio + httpx gọi trực tiếp đến
        Ollama endpoint /api/embed (không qua LangChain để tối đa hiệu suất).
        - Ingest tăng dần (không-reset): chỉ embed + upsert chunk có point_id CHƯA
          có trong collection (chunk mới/đã sửa); chunk không đổi được bỏ qua
        - asyncio.gather(): toàn bộ batch embed được submit đồng thời
        - asyncio.Semaphore(INGEST_EMBED_WORKERS): giới hạn số request embed
          đồng thời, tránh làm quá tải GPU/CPU
        - AsyncQdrantClient: upsert vector không blocking
        Sau mỗi batch embed+upsert, kết quả được ghi vào Qdrant theo batch
        kích thước UPSERT_BATCH_SIZE.

    save_graph() (tùy chọn, khi GRAPH_ENABLED=true)
        Ánh xạ mỗi chunk vào Neo4j theo mô hình:
        (:Project)-[:HAS_DOCUMENT]->(:Document)-[:HAS_CHUNK]->(:Chunk)
        Nếu GRAPH_ENTITY_EXTRACTION=true, LLM trích xuất thực thể từ nội dung
        chunk và lưu quan hệ (:Chunk)-[:MENTIONS]->(:Entity) và
        (:Entity)-[:CO_OCCURS_WITH]->(:Entity).
        Ingest không-reset chỉ ghi (và trích xuất thực thể cho) chunk chưa có node
        trong Neo4j — xem _plan_graph_writes().

Idempotency & ingest tăng dần
-----------------------------
make_point_id() sinh UUID5 tất định từ tổ hợp (relative_path, loader_index,
chunk_index, content_hash, section, embedding_model). Ingest không-reset tra trước các ID
đã có trong collection (retrieve theo trang, không lấy payload/vector) và chỉ
embed + upsert chunk có ID mới → chạy lại /ingest khi không có gì đổi KHÔNG gọi
Ollama lần nào (`skipped_unchanged` trong response).
F11: ingest không-reset còn xóa các point (và Chunk Neo4j) KHÔNG thuộc lần ingest
hiện tại — chunk của file đã sửa/xóa/đổi tên — để index không giữ nội dung cũ.
Tập giữ lại là MỌI chunk hiện tại (mới + không đổi), không chỉ chunk vừa upsert.
Lưu ý: payload của chunk không đổi KHÔNG được ghi lại (doc_type/module suy luận,
source_path, created_at giữ giá trị lần embed đầu) — sau khi đổi luật suy luận
metadata hoặc RAW_DATA_DIR, chạy /reset-ingest để làm mới.
reset=True (M5 blue/green): embed lại toàn bộ vào một collection VẬT LÝ MỚI
`{collection}__v{unix_ms}`; chỉ khi MỌI batch thành công thì alias Qdrant `{collection}`
mới được trỏ sang collection mới (thao tác alias nguyên tử) rồi collection vật lý cũ mới
bị xóa. Reset lỗi (Ollama down, model chưa pull, một batch lỗi...) → index cũ giữ nguyên,
collection mới bị xóa (response: reset_applied=false, failed_batches, batch_error).
Truy vấn luôn dùng tên `{collection}` (alias). Collection thật cũ cùng tên (tạo trước
khi có blue/green) bị xóa ngay trước khi tạo alias — cửa sổ trống chỉ vài ms.

Định dạng collection (M2 hybrid)
--------------------------------
Collection mới: named dense vector "dense" (COSINE) + sparse vector "sparse"
(Modifier.IDF, xem rag_sparse.py) + payload index keyword cho module/project/doc_type
(M6). Collection CŨ (một vector dense không tên, tạo trước thay đổi này) vẫn dùng được:
ingest không-reset ghi tiếp đúng định dạng cũ, truy vấn chỉ-dense kèm cảnh báo — chạy
POST /reset-ingest một lần để chuyển sang hybrid.

Khóa theo project (M5)
----------------------
Hai lần ingest CÙNG project không chạy song song: lần sau nhận ProjectBusyError (API trả
HTTP 409) thay vì chen vào giữa pipeline của lần trước. Ingest toàn bộ (project=None) bỏ
qua project đang bận (status "busy" trong details).

Metadata của mỗi chunk trong Qdrant
------------------------------------
Mỗi PointStruct có payload đầy đủ:
    source_file     — tên file gốc
    relative_path   — đường dẫn tương đối trong data/raw/
    file_type       — phần mở rộng (md, pdf, py ...)
    chunk_index     — số thứ tự chunk trong file
    content_hash    — SHA-256 hash nội dung chunk (dùng cho idempotency)
    embedding_model — tên model embedding đã dùng
    module          — tên thư mục con (dùng để filter theo module trong /ask)
    doc_type        — loại tài liệu: prd, schema, api, architecture, spec, other
    chunk_type      — loại nội dung: paragraph, table, code, heading
    language        — ngôn ngữ lập trình nếu là code chunk
    status          — trạng thái: active
    created_at      — timestamp ISO 8601 lúc ingest
    page_content    — nội dung văn bản đầy đủ của chunk
    project         — tên project

Suy luận module từ cấu trúc thư mục
-------------------------------------
    data/raw/{project}/{module}/file.md  →  chunk.module = tên thư mục con
    data/raw/{project}/file.md           →  chunk.module = project
Module được dùng bởi POST /ask với tham số module= để lọc kết quả search.

Các biến môi trường sử dụng
----------------------------
    EMBEDDING_MODEL       — tên model Ollama để embed
    OLLAMA_BASE_URL       — URL Ollama server
    QDRANT_URL            — URL Qdrant server
    COLLECTION_NAME       — tiền tố tên collection
    CHUNK_SIZE            — kích thước chunk (đơn vị theo CHUNK_LENGTH_UNIT)
    CHUNK_OVERLAP         — overlap giữa chunk kề nhau (cùng đơn vị)
    CHUNK_LENGTH_UNIT     — "chars" (mặc định, như trước) | "tokens" (ước lượng offline:
                            mỗi từ ~ceil(len/4) token, mỗi dấu câu 1 token)
    EMBED_QUERY_INSTRUCTION — instruction cho câu hỏi kiểu Qwen3-Embedding
                            ("Instruct: ...\nQuery: ..."); rỗng = mặc định, "off"/"none"
                            = tắt (model embedding không dùng instruction). Tài liệu không đổi.
    UPSERT_BATCH_SIZE     — số vector upsert vào Qdrant mỗi batch
    INGEST_EMBED_WORKERS  — số request embed asyncio đồng thời
    INGEST_EMBED_RETRIES  — số lần thử embed một batch lúc ingest (mặc định 3)
    RAG_TIMEOUT           — timeout httpx (giây) mỗi lần gọi Ollama /api/embed, cả
                            batch ingest lẫn embed câu hỏi (mặc định 600)
    OLLAMA_REQUEST_TIMEOUT — timeout httpx (giây) mỗi lần gọi CHAT_MODEL: entity
                            extraction lúc ingest và /ask của app.py (mặc định 600;
                            <= 0 = không giới hạn)
    GRAPH_ENABLED         — true/false bật Neo4j
    GRAPH_ENTITY_EXTRACTION — true/false bật LLM entity extraction
    NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD / NEO4J_DATABASE
"""

import asyncio
import bisect
import hashlib
import importlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
import warnings
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import rag_metrics
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    ExtendedPointId,
    Modifier,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from rag_sparse import document_sparse


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None:
        raise RuntimeError(
            f"Required environment variable '{name}' is not set")
    return value


LOG_LEVEL = _require_env("LOG_LEVEL")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("rag-ingest")

RAW_DATA_DIR = _require_env("RAW_DATA_DIR")
OLLAMA_BASE_URL = _require_env("OLLAMA_BASE_URL")
QDRANT_URL = _require_env("QDRANT_URL")
COLLECTION_NAME = _require_env("COLLECTION_NAME")
EMBEDDING_MODEL = _require_env("EMBEDDING_MODEL")

CHUNK_SIZE = int(_require_env("CHUNK_SIZE"))
CHUNK_OVERLAP = int(_require_env("CHUNK_OVERLAP"))
UPSERT_BATCH_SIZE = int(_require_env("UPSERT_BATCH_SIZE"))
# M3: đơn vị đo CHUNK_SIZE/CHUNK_OVERLAP. "chars" (mặc định) giữ nguyên ngữ nghĩa cũ;
# "tokens" dùng ước lượng token offline (_approx_tokens) — không tải tokenizer nào.
CHUNK_LENGTH_UNIT: str = os.environ.get("CHUNK_LENGTH_UNIT", "chars").strip().lower() or "chars"
# M1: Qwen3-Embedding được huấn luyện với instruction cho phía CÂU HỎI
# ("Instruct: {task}\nQuery: {q}"); tài liệu embed nguyên văn (không cần re-ingest).
# Chuỗi rỗng = tắt prefix (dùng cho model embedding không cần instruction).
_DEFAULT_EMBED_QUERY_INSTRUCTION = (
    "Given a technical question about a software project, retrieve relevant passages "
    "from the project's technical documentation and source code that answer the question"
)


def _embed_query_instruction(raw: str | None) -> str:
    """Rỗng/không đặt → mặc định (compose luôn truyền biến, kể cả rỗng); off/none → tắt."""
    value = (raw or "").strip()
    if not value:
        return _DEFAULT_EMBED_QUERY_INSTRUCTION
    if value.lower() in {"off", "none", "false", "0", "disabled"}:
        return ""
    return value


EMBED_QUERY_INSTRUCTION: str = _embed_query_instruction(os.environ.get("EMBED_QUERY_INSTRUCTION"))
# Số batch embed/upsert chạy đồng thời trong asyncio pipeline.
# Giá trị này cân bằng giữa hiệu suất và ổn định GPU — tăng khi có nhiều
# GPU/CPU sẵn có và OLLAMA_NUM_PARALLEL lớn.
INGEST_EMBED_WORKERS: int = max(1, int(os.environ.get("INGEST_EMBED_WORKERS", "1")))

GRAPH_ENABLED: bool = os.environ.get("GRAPH_ENABLED", "true").lower() == "true"
GRAPH_ENTITY_EXTRACTION: bool = os.environ.get(
    "GRAPH_ENTITY_EXTRACTION", "false").lower() == "true"
CHAT_MODEL: str | None = os.environ.get("CHAT_MODEL")
# Timeout (giây) httpx cho mỗi lời gọi CHAT_MODEL (entity extraction lúc ingest, /ask ở
# app.py). Mặc định khớp `${OLLAMA_REQUEST_TIMEOUT:-600}` của rag-api trong
# docker-compose.yml; <= 0 = không giới hạn (cùng quy ước với agent-api/llm.py).
# ChatOllama gọi Ollama ở chế độ stream nên đây là giới hạn thời gian tới token đầu
# tiên (gồm load/swap model) và khoảng lặng giữa hai chunk — không phải tổng thời gian.
OLLAMA_REQUEST_TIMEOUT: float = float(os.environ.get("OLLAMA_REQUEST_TIMEOUT", "600"))


def make_chat_model(model: str, *, temperature: float) -> ChatOllama:
    """Tạo ChatOllama với timeout httpx THẬT cho rag-api (dùng chung ingest + app.py).

    langchain-ollama 0.3.x KHÔNG có field `request_timeout`: kwarg đó bị pydantic bỏ qua
    im lặng → httpx client chạy với timeout=None (vô hạn), một lời gọi treo sẽ chiếm
    slot Ollama duy nhất mãi mãi. Timeout phải đi qua `client_kwargs={"timeout": ...}`
    (chuyển thẳng vào httpx.Client bên trong ollama.Client). Dict `client_kwargs` tạo MỚI
    mỗi lần vì ChatOllama ghi thêm header vào dict này.
    """
    timeout = OLLAMA_REQUEST_TIMEOUT if OLLAMA_REQUEST_TIMEOUT > 0 else None
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        client_kwargs={"timeout": timeout},
    )

_graph_module: ModuleType | None = None
if GRAPH_ENABLED:
    try:
        # import_module (thay vì `import graph as ...`) để biến giữ kiểu ModuleType | None
        # nhất quán cho mypy; hành vi y hệt — lỗi import (thiếu neo4j...) vẫn rơi vào except.
        _graph_module = importlib.import_module("graph")
    except Exception as _graph_import_err:
        logger.warning(
            "Neo4j graph module unavailable, running Qdrant-only: %s", _graph_import_err)
        GRAPH_ENABLED = False


def get_collection_name(project: str) -> str:
    """Tạo tên Qdrant collection theo quy ước {COLLECTION_NAME}__{project}.

    Dùng hai dấu gạch dưới __ làm separator để tránh nhầm lẫn với dấu gạch
    trong tên project (ví dụ: "yan_raw_docs__my-project").
    """
    return f"{COLLECTION_NAME}__{project}"


class InvalidProjectError(ValueError):
    """F6: tên project không hợp lệ — API trả HTTP 400 thay vì chạm vào filesystem/Qdrant."""


# F6: tên project đi thẳng vào đường dẫn filesystem (RAW_DATA_DIR/{project}) và tên
# Qdrant collection ({COLLECTION_NAME}__{project}) → chỉ chấp nhận MỘT thành phần tên
# đơn giản: ký tự đầu là chữ/số, sau đó chữ/số/'_'/'.'/'-', tối đa 128 ký tự.
# Chặn "", ".", "..", "/", "~", đường dẫn tuyệt đối, dấu phân cách, khoảng trắng và
# thư mục ẩn (".git"). \w khớp cả chữ Unicode để không làm vỡ project tên tiếng Việt.
_PROJECT_NAME_RE = re.compile(r"[^\W_][\w.-]{0,127}")


def validate_project_name(project: str) -> str:
    """F6 — trả về *project* nếu hợp lệ, ngược lại raise InvalidProjectError."""
    if not isinstance(project, str) or not _PROJECT_NAME_RE.fullmatch(project):
        raise InvalidProjectError(
            f"Tên project không hợp lệ: {project!r}. Chỉ chấp nhận chữ, số, '_', '.', '-' "
            "(ký tự đầu là chữ hoặc số, tối đa 128 ký tự), không chứa dấu phân cách đường dẫn."
        )
    return project


def project_dir_for(project: str, raw_data_dir: str | None = None) -> Path:
    """F6 — kiểm tra *project* rồi trả về thư mục RAW_DATA_DIR/{project}.

    Hai lớp chặn: (1) regex tên đơn thành phần; (2) resolve() (theo cả symlink) và
    bắt buộc kết quả nằm TRONG RAW_DATA_DIR, khác chính RAW_DATA_DIR — chặn symlink
    trỏ ra ngoài thư mục dữ liệu. Raise InvalidProjectError nếu không hợp lệ.
    """
    validate_project_name(project)
    root = Path(raw_data_dir or RAW_DATA_DIR)
    project_dir = root / project
    real_root = root.resolve()
    real_dir = project_dir.resolve()
    if real_dir == real_root or not real_dir.is_relative_to(real_root):
        raise InvalidProjectError(f"Project {project!r} trỏ ra ngoài RAW_DATA_DIR.")
    return project_dir


def get_projects(raw_data_dir: str = RAW_DATA_DIR) -> list[str]:
    """Trả về danh sách tên project đã sắp xếp — là các thư mục con cấp 1 trong raw_data_dir.

    Mỗi thư mục con tương ứng một project độc lập với collection Qdrant riêng.
    Trả về [] nếu raw_data_dir không tồn tại.
    F6: bỏ qua thư mục có tên không hợp lệ (thư mục ẩn, có khoảng trắng...) hoặc là
    symlink trỏ ra ngoài raw_data_dir — cùng quy tắc với project_dir_for().
    """
    root = Path(raw_data_dir)
    if not root.exists():
        return []
    names: list[str] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        try:
            project_dir_for(p.name, raw_data_dir)
        except InvalidProjectError as exc:
            if not p.name.startswith("."):
                logger.warning("Bỏ qua thư mục project: %s", exc)
            continue
        names.append(p.name)
    return sorted(names)


SUPPORTED_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".log",
    ".json",
    ".jsonl",
    ".yml",
    ".yaml",
    ".xml",
    ".html",
    ".markdown",
    ".htm",
    ".sql",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".cs",
    ".java",
    ".go",
    ".rs",
    ".sh",
}


def _safe_load_text(path: Path) -> list[Document]:
    encodings = ["utf-8", "utf-8-sig", "latin-1"]

    last_error: Exception | None = None
    for encoding in encodings:
        try:
            return TextLoader(str(path), encoding=encoding).load()
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise RuntimeError(f"Cannot load text file {path}: {last_error}")


def _load_single_file(path: Path, root: Path) -> list[Document]:
    """Tải một file và gắn metadata. Trả về [] nếu không hỗ trợ hoặc lỗi."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        elif suffix == ".docx":
            loaded = Docx2txtLoader(str(path)).load()
        elif suffix in SUPPORTED_TEXT_EXTENSIONS:
            loaded = _safe_load_text(path)
        else:
            logger.info("Skipping unsupported file: %s", path)
            return []
    except Exception:  # noqa: BLE001
        logger.exception("Failed to load file: %s", path)
        return []

    relative_path = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
    for index, doc in enumerate(loaded):
        doc.metadata.update(
            {
                "source_file": path.name,
                "source_path": str(path),
                "relative_path": relative_path,
                "file_type": suffix.replace(".", ""),
                "loader_index": index,
            }
        )
    return loaded


def load_documents(raw_data_dir: str = RAW_DATA_DIR) -> list[Document]:
    """
    Tải tất cả file được hỗ trợ từ *raw_data_dir* song song (ThreadPoolExecutor).

    Phương pháp tải theo đuôi file:
      .pdf   → PyPDFLoader (mỗi trang = 1 Document)
      .docx  → Docx2txtLoader (toàn bộ file = 1 Document)
      others → TextLoader (thử nhiều encoding: utf-8, utf-8-sig, latin-1)

    Mỗi Document được đính kèm metadata: source_file, source_path,
    relative_path (tương đối với raw_data_dir), file_type, loader_index.
    File không hỗ trợ sẽ bị bỏ qua; lỗi tải sẽ được log và bỏ qua.
    """
    docs: list[Document] = []
    root = Path(raw_data_dir)

    logger.info("Loading raw documents from: %s", root)

    if not root.exists():
        logger.warning("Raw data directory does not exist: %s", root)
        return docs

    file_paths = sorted(p for p in root.rglob("*") if p.is_file())
    if not file_paths:
        logger.info("Loaded document units: 0")
        return docs

    max_workers = min(8, len(file_paths))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="loader") as pool:
        futures = [pool.submit(_load_single_file, p, root) for p in file_paths]
        for f in futures:
            docs.extend(f.result())

    logger.info("Loaded document units: %s", len(docs))
    return docs


# ── Chia chunk (M3) ────────────────────────────────────────────────────────────

# Breadcrumb "file › H1 › H2" — gắn TRƯỚC văn bản được embed (dense + sparse) và lưu ở
# payload `section`; payload `page_content` giữ nguyên chunk gốc.
BREADCRUMB_SEP = " › "
_EMBED_TEXT_SEP = "\n\n"
_MD_EXTENSIONS = frozenset({"md", "markdown"})
# Ngôn ngữ langchain hỗ trợ tách theo cú pháp (class/def/function...). .sql/.sh không có
# trong langchain_text_splitters.Language → dùng splitter mặc định.
_CODE_LANGUAGES: dict[str, Language] = {
    "py": Language.PYTHON,
    "js": Language.JS,
    "jsx": Language.JS,
    "ts": Language.TS,
    "tsx": Language.TS,
    "java": Language.JAVA,
    "go": Language.GO,
    "rs": Language.RUST,
    "cs": Language.CSHARP,
}
_DEFAULT_SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]
_TOKEN_PIECE_RE = re.compile(r"\w+|[^\w\s]")
_MD_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_MD_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
# Nối các trang PDF trước khi cắt chunk.
_PDF_PAGE_JOIN = "\n\n"


def _approx_tokens(text: str) -> int:
    """Ước lượng số token OFFLINE (không tải tokenizer): mỗi từ ~ceil(len/4) token
    (BPE tách từ dài/tiếng Việt có dấu thành nhiều mảnh), mỗi dấu câu 1 token."""
    total = 0
    for piece in _TOKEN_PIECE_RE.findall(text):
        total += math.ceil(len(piece) / 4) if (piece[0].isalnum() or piece[0] == "_") else 1
    return total


def _length_function() -> Any:
    return _approx_tokens if CHUNK_LENGTH_UNIT == "tokens" else len


def _make_splitter(file_type: str, *, add_start_index: bool = False) -> RecursiveCharacterTextSplitter:
    """Splitter theo loại file; đọc CHUNK_SIZE/CHUNK_OVERLAP lúc gọi (test monkeypatch được)."""
    length_function = _length_function()
    language = Language.MARKDOWN if file_type in _MD_EXTENSIONS else _CODE_LANGUAGES.get(file_type)
    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(
            language,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=length_function,
            add_start_index=add_start_index,
        )
    return RecursiveCharacterTextSplitter(
        separators=_DEFAULT_SEPARATORS,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=length_function,
        add_start_index=add_start_index,
    )


def _breadcrumb_root(doc: Document) -> str:
    return str(doc.metadata.get("relative_path") or doc.metadata.get("source_file") or "")


def _markdown_sections(text: str) -> list[tuple[list[str], str]]:
    """Tách Markdown theo heading ATX (# .. ######), giữ NGUYÊN VĂN nội dung.

    Trả về [(danh sách heading cha→con, văn bản section)]. Heading trong code fence
    (``` / ~~~) bị bỏ qua. Section chỉ có dòng heading (vd. "# Tiêu đề" ngay trước
    "## Mục con") được gộp vào section kế tiếp để không sinh chunk rỗng nghĩa.

    Không dùng MarkdownHeaderTextSplitter của langchain vì nó nối lại các dòng bằng
    "  \\n" (mất dòng trống phân đoạn, bảng/list bị biến dạng) — chunk phải giữ nguyên văn.
    """
    raw_sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    headers: list[str] = []
    buf: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        fence_match = _MD_FENCE_RE.match(bare)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
            elif marker[0] == fence[0] and len(marker) >= fence[1]:
                fence = None
            buf.append(line)
            continue
        heading = _MD_HEADING_RE.match(bare) if fence is None else None
        if heading:
            if buf:
                raw_sections.append((headers, "".join(buf)))
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip()))
            headers = [title for _, title in stack]
            buf = [line]
        else:
            buf.append(line)
    if buf:
        raw_sections.append((headers, "".join(buf)))

    sections: list[tuple[list[str], str]] = []
    carry = ""
    last_headers: list[str] = []
    for hdrs, body in raw_sections:
        non_blank = [ln for ln in body.splitlines() if ln.strip()]
        if not non_blank:
            continue
        if len(non_blank) == 1 and _MD_HEADING_RE.match(non_blank[0]):
            carry += body if body.endswith("\n") else body + "\n"
            last_headers = hdrs
            continue
        sections.append((hdrs, carry + body))
        carry = ""
    if carry:
        sections.append((last_headers, carry))
    return sections


def _split_markdown(doc: Document) -> list[Document]:
    splitter = _make_splitter("md")
    root = _breadcrumb_root(doc)
    out: list[Document] = []
    for headers, text in _markdown_sections(doc.page_content):
        section = BREADCRUMB_SEP.join([root, *headers]) if root else BREADCRUMB_SEP.join(headers)
        for piece in splitter.split_text(text):
            out.append(Document(page_content=piece, metadata={**doc.metadata, "section": section}))
    return out


def _split_plain(doc: Document) -> list[Document]:
    """Code (theo ngôn ngữ) và văn bản thường: cắt theo độ dài, breadcrumb = đường dẫn file."""
    splitter = _make_splitter(str(doc.metadata.get("file_type", "")))
    section = _breadcrumb_root(doc)
    return [
        Document(page_content=piece, metadata={**doc.metadata, "section": section})
        for piece in splitter.split_text(doc.page_content)
    ]


def _split_pdf(pages: list[Document]) -> list[Document]:
    """Gộp mọi trang của một PDF rồi mới cắt chunk — chunk không bị cắt cụt ở biên trang.

    Vị trí bắt đầu/kết thúc của chunk trong văn bản gộp được ánh xạ ngược ra số trang
    (page_start/page_end, đánh số từ 1) để trích dẫn vẫn chỉ đúng trang.
    """
    pages = sorted(pages, key=lambda d: int(d.metadata.get("loader_index", 0) or 0))
    starts: list[int] = []
    numbers: list[int] = []
    parts: list[str] = []
    pos = 0
    for i, page in enumerate(pages):
        try:
            number = int(page.metadata.get("page", i)) + 1
        except (TypeError, ValueError):
            number = i + 1
        starts.append(pos)
        numbers.append(number)
        parts.append(page.page_content)
        pos += len(page.page_content) + len(_PDF_PAGE_JOIN)
    merged = _PDF_PAGE_JOIN.join(parts)
    meta = {k: v for k, v in pages[0].metadata.items() if k not in ("page", "page_label", "start_index")}
    meta["loader_index"] = 0
    meta["section"] = _breadcrumb_root(pages[0])
    splitter = _make_splitter("pdf", add_start_index=True)
    out: list[Document] = []
    for chunk in splitter.create_documents([merged], metadatas=[meta]):
        start = max(0, int(chunk.metadata.pop("start_index", 0) or 0))
        end = max(start, start + len(chunk.page_content) - 1)
        chunk.metadata["page_start"] = numbers[max(0, bisect.bisect_right(starts, start) - 1)]
        chunk.metadata["page_end"] = numbers[max(0, bisect.bisect_right(starts, end) - 1)]
        out.append(chunk)
    return out


def split_documents(docs: list[Document]) -> list[Document]:
    """
    Cắt tài liệu thành chunk theo loại file (M3, xem docstring module):
    Markdown theo heading → độ dài; code theo cú pháp ngôn ngữ; PDF gộp trang → độ dài.
    Mỗi chunk có metadata `section` (breadcrumb "file › H1 › H2") và được đính thêm:
    chunk_index, content_hash (SHA-256), chunk_size, chunk_overlap, embedding_model.
    """
    units: list[Document | list[Document]] = []
    pdf_groups: dict[str, list[Document]] = {}
    for doc in docs:
        if doc.metadata.get("file_type") == "pdf":
            pdf_key = str(doc.metadata.get("relative_path", ""))
            if pdf_key not in pdf_groups:
                pdf_groups[pdf_key] = []
                units.append(pdf_groups[pdf_key])
            pdf_groups[pdf_key].append(doc)
        else:
            units.append(doc)

    chunks: list[Document] = []
    for unit in units:
        if isinstance(unit, list):
            chunks.extend(_split_pdf(unit))
        elif str(unit.metadata.get("file_type", "")) in _MD_EXTENSIONS:
            chunks.extend(_split_markdown(unit))
        else:
            chunks.extend(_split_plain(unit))

    # A7: chunk_index đánh số THEO TỪNG FILE (0..n trong mỗi file) thay vì global
    # toàn project → thêm/xóa một file không làm dịch chunk_index của file khác.
    per_file_index: dict[tuple, int] = {}
    for chunk in chunks:
        key = (
            chunk.metadata.get("relative_path", ""),
            chunk.metadata.get("loader_index", ""),
        )
        idx = per_file_index.get(key, 0)
        per_file_index[key] = idx + 1
        content_hash = hashlib.sha256(
            chunk.page_content.encode("utf-8")).hexdigest()
        chunk.metadata.update(
            {
                "chunk_index": idx,
                "content_hash": content_hash,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "embedding_model": EMBEDDING_MODEL,
            }
        )

    logger.info("Created chunks: %s", len(chunks))
    return chunks


def embed_text_for(chunk: Document) -> str:
    """Văn bản thực sự được embed (dense) và token hóa (sparse): breadcrumb + chunk."""
    section = str(chunk.metadata.get("section") or "")
    return f"{section}{_EMBED_TEXT_SEP}{chunk.page_content}" if section else chunk.page_content


def make_point_id(chunk: Document) -> str:
    """
    UUID xác định (deterministic) để /ingest trở thành idempotent với các chunk không thay đổi.
    Chạy lại /ingest trên cùng file sẽ cập nhật cùng point ID thay vì tạo điểm trùng lặp.
    `section` (breadcrumb) nằm trong ID vì nó là một phần văn bản được embed: đổi tên
    heading cha → vector khác → phải embed lại dù chunk không đổi.
    """
    raw = "|".join(
        [
            str(chunk.metadata.get("relative_path", "")),
            str(chunk.metadata.get("loader_index", "")),
            str(chunk.metadata.get("chunk_index", "")),
            str(chunk.metadata.get("content_hash", "")),
            str(chunk.metadata.get("section", "")),
            str(chunk.metadata.get("embedding_model", "")),
        ]
    )

    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def batched(items: list[Document], batch_size: int) -> Iterable[list[Document]]:
    """Phân trang danh sách *items* thành các lô kích thước *batch_size*."""
    for start in range(0, len(items), batch_size):
        yield items[start: start + batch_size]


# ── Trích xuất thực thể (M4) ─────────────────────────────────────────────────────

# Mỗi lời gọi LLM nhận một "cửa sổ" chunk liên tiếp của CÙNG tài liệu tới ~N ký tự —
# phủ toàn bộ tài liệu (trước đây chỉ 2000 ký tự đầu của 5 chunk đầu).
_ENTITY_WINDOW_CHARS = 6000
_ENTITY_MIN_LEN = 3
# Thực thể quá chung chung → nối mọi chunk với nhau, làm nhiễu graph enrichment.
_ENTITY_STOPWORDS = frozenset({
    "api", "apis", "app", "application", "class", "client", "code", "component",
    "components", "data", "database", "document", "feature", "features", "field", "file",
    "function", "id", "ids", "module", "name", "other", "server", "service", "services",
    "system", "systems", "table", "the", "type", "user", "users", "value", "and", "for",
})


def normalize_entity_name(name: Any) -> str:
    """Tên hiển thị: bỏ khoảng trắng đầu/cuối, gộp khoảng trắng liên tiếp."""
    return " ".join(str(name or "").split())


def entity_key(name: Any) -> str:
    """Khóa so khớp: tên đã chuẩn hóa + casefold ("JWT  Token" ≡ "jwt token")."""
    return normalize_entity_name(name).casefold()


def _clean_entities(raw: Any) -> list[dict]:
    """Lọc output LLM: bỏ phần tử sai kiểu, tên < 3 ký tự, stopword ("API"...), trùng khóa."""
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    out: list[dict] = []
    for ent in raw:
        if not isinstance(ent, dict):
            continue
        name = normalize_entity_name(ent.get("name"))
        key = name.casefold()
        if len(key) < _ENTITY_MIN_LEN or key in _ENTITY_STOPWORDS or key in seen:
            continue
        if not any(ch.isalnum() for ch in key):
            continue
        seen.add(key)
        out.append({"name": name, "type": str(ent.get("type") or "Other")})
    return out


def _entity_pattern(key: str) -> re.Pattern:
    body = r"\s+".join(re.escape(word) for word in key.split(" "))
    return re.compile(rf"(?<!\w){body}(?!\w)")


def entities_in_text(entities: list[dict], text: str) -> list[dict]:
    """Thực thể xuất hiện trong *text* theo RANH GIỚI TỪ (không khớp chuỗi con:
    "auth" không khớp "author"), không phân biệt hoa/thường, chịu khoảng trắng khác nhau."""
    folded = text.casefold()
    return [e for e in entities if _entity_pattern(entity_key(e.get("name"))).search(folded)]


def _entity_windows(pairs: list[tuple]) -> list[list[tuple]]:
    """Gom (chunk, point_id) liên tiếp thành cửa sổ tổng ≤ _ENTITY_WINDOW_CHARS ký tự."""
    windows: list[list[tuple]] = []
    current: list[tuple] = []
    size = 0
    for chunk, pid in pairs:
        n = len(chunk.page_content)
        if current and size + n > _ENTITY_WINDOW_CHARS:
            windows.append(current)
            current, size = [], 0
        current.append((chunk, pid))
        size += n + 2
    if current:
        windows.append(current)
    return windows


def _extract_entities_for_document(doc_text: str, llm: ChatOllama) -> list[dict]:
    """
    Gọi LLM để trích xuất thực thể có tên từ một cửa sổ văn bản của tài liệu.
    Trả về danh sách dict {name, type}.  Lỗi trả về [] (không gây dừng ingest).
    """
    prompt = (
        "Extract named entities (features, components, APIs, services, concepts) "
        "from this technical text.\n"
        'Return ONLY a JSON array: [{"name": "...", "type": "Feature|Component|API|Service|Concept|Other"}]\n'
        "Use the exact spelling found in the text. Skip generic words (API, data, user, system).\n"
        "Return [] if none found. No explanation — just the JSON array.\n\n"
        f"Text:\n{doc_text[:2 * _ENTITY_WINDOW_CHARS]}"
    )
    try:
        content = str(llm.invoke(prompt).content).strip()
        start = content.find("[")
        end = content.rfind("]") + 1
        if 0 <= start < end:
            parsed = json.loads(content[start:end])
            return parsed if isinstance(parsed, list) else []
    except Exception as exc:
        logger.warning("Entity extraction failed: %s", exc)
    return []


def _extract_and_save_entities(graph_module: ModuleType, project: str, new_pairs: list[tuple]) -> int:
    """Trích xuất thực thể cho các chunk MỚI theo cửa sổ, gán thực thể vào chunk theo ranh
    giới từ trong chính chunk đó. Trả về số chunk có thực thể."""
    assert CHAT_MODEL is not None
    # Timeout thật qua client_kwargs (xem make_chat_model).
    llm = make_chat_model(CHAT_MODEL, temperature=0)
    by_doc: dict[str, list[tuple]] = {}
    for chunk, pid in new_pairs:
        by_doc.setdefault(_doc_key(chunk), []).append((chunk, pid))
    tagged = 0
    for pairs in by_doc.values():
        pairs.sort(key=lambda p: int(p[0].metadata.get("chunk_index", 0) or 0))
        for window in _entity_windows(pairs):
            window_text = "\n\n".join(c.page_content for c, _ in window)
            entities = _clean_entities(_extract_entities_for_document(window_text, llm))
            if not entities:
                continue
            for chunk, pid in window:
                matched = entities_in_text(entities, chunk.page_content)
                if matched:
                    graph_module.save_entities(pid, matched, project)
                    tagged += 1
    return tagged


def _doc_key(chunk: Document) -> str:
    """Khóa tài liệu: relative_path (hai file cùng tên ở hai thư mục không bị gộp)."""
    return str(chunk.metadata.get("relative_path") or chunk.metadata.get("source_file") or "unknown")


# Timeout (giây) httpx cho MỌI lần gọi Ollama /api/embed của rag-api: embed câu hỏi
# (embed_texts, dùng bởi /ask và /retrieve) lẫn từng batch lúc ingest
# (_run_async_pipeline). Mặc định khớp `${RAG_TIMEOUT:-600}` trong docker-compose.yml.
_EMBED_HTTP_TIMEOUT: float = float(os.environ.get("RAG_TIMEOUT", "600"))


def format_query_for_embedding(question: str) -> str:
    """M1 — câu hỏi theo định dạng instruction của Qwen3-Embedding (tắt khi instruction rỗng)."""
    if not EMBED_QUERY_INSTRUCTION:
        return question
    return f"Instruct: {EMBED_QUERY_INSTRUCTION}\nQuery: {question}"


def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    """A1 — đường embed DUY NHẤT, dùng chung cho ingest (đồng bộ) và /ask, /retrieve.

    Gọi thẳng Ollama /api/embed với CÙNG contract như batch ingest
    ({"model": EMBEDDING_MODEL, "input": [...]}). *is_query*=True → mỗi text được bọc
    instruction (format_query_for_embedding); tài liệu (False) embed nguyên văn.
    """
    inputs = [format_query_for_embedding(t) for t in texts] if is_query else list(texts)
    started = time.perf_counter()
    with httpx.Client(timeout=_EMBED_HTTP_TIMEOUT) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBEDDING_MODEL, "input": inputs},
        )
        resp.raise_for_status()
        embeddings = resp.json()["embeddings"]
    rag_metrics.EMBED_LATENCY.labels(kind="query" if is_query else "document").observe(
        time.perf_counter() - started)
    return embeddings


# R2: số lần THỬ (gồm lần đầu) khi embed một batch lúc ingest (OOM/transient HTTP).
# Mặc định khớp `${INGEST_EMBED_RETRIES:-3}` trong docker-compose.yml; kẹp tối thiểu 1
# — giá trị 0 trước đây làm vòng lặp không chạy lần nào và batch lỗi vì vectors=None.
_INGEST_EMBED_RETRIES: int = max(1, int(os.environ.get("INGEST_EMBED_RETRIES", "3")))


# ── Collection Qdrant: định dạng hybrid, alias blue/green, payload index (M2/M5/M6) ──

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
# M6: payload index keyword cho các trường dùng để lọc (module) / thống kê.
PAYLOAD_INDEX_FIELDS: tuple[str, ...] = ("module", "project", "doc_type")


def physical_collection_name(collection_name: str) -> str:
    """Tên collection VẬT LÝ cho blue/green: `{collection}__v{unix_ms}`; alias = `{collection}`."""
    return f"{collection_name}__v{time.time_ns() // 1_000_000}"


def _is_physical_of(collection_name: str, candidate: str) -> bool:
    return re.fullmatch(re.escape(collection_name) + r"__v\d+", candidate) is not None


def _alias_map(client: QdrantClient) -> dict[str, str]:
    """{alias: collection vật lý}. Raise nếu Qdrant lỗi (KHÔNG nuốt lỗi: point_alias cần biết
    chắc tên là alias hay collection thật trước khi xóa)."""
    return {a.alias_name: a.collection_name for a in client.get_aliases().aliases}


def alias_target(client: QdrantClient, name: str) -> str | None:
    """Collection vật lý mà alias *name* trỏ tới (None nếu không phải alias / lỗi)."""
    try:
        return _alias_map(client).get(name)
    except Exception as exc:
        logger.debug("Không đọc được alias Qdrant: %s", exc)
        return None


def index_exists(client: QdrantClient, name: str) -> bool:
    """True nếu *name* là collection thật hoặc alias đang trỏ tới một collection."""
    if client.collection_exists(name):
        return True
    return alias_target(client, name) is not None


def collection_vector_size(client: QdrantClient, collection_name: str) -> int | None:
    """A2 — trả về số chiều vector DENSE của collection (None nếu không đọc được).

    Hỗ trợ cả collection cũ (một vector không tên) lẫn collection hybrid (named vector
    "dense"). Dùng chung cho app.py (phát hiện EMBEDDING_MODEL đổi số chiều → yêu cầu
    /reset-ingest) và ingest (biết vector size mà KHÔNG phải gọi embed).
    """
    try:
        params: Any = client.get_collection(collection_name).config.params.vectors
        if hasattr(params, "size"):
            return int(params.size)
        if isinstance(params, dict) and params:
            first = params.get(DENSE_VECTOR_NAME) or next(iter(params.values()))
            size = getattr(first, "size", None)
            return int(size) if size else None
    except Exception as exc:
        logger.debug("A2: không đọc được vector size của %s: %s", collection_name, exc)
    return None


def collection_is_hybrid(client: QdrantClient, collection_name: str) -> bool:
    """True nếu collection có named dense "dense" + sparse "sparse" (định dạng M2)."""
    try:
        params: Any = client.get_collection(collection_name).config.params
    except Exception as exc:
        logger.debug("Không đọc được config của %s: %s", collection_name, exc)
        return False
    vectors = params.vectors
    sparse = params.sparse_vectors or {}
    return isinstance(vectors, dict) and DENSE_VECTOR_NAME in vectors and SPARSE_VECTOR_NAME in sparse


def ensure_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """M6 — tạo payload index keyword cho PAYLOAD_INDEX_FIELDS (idempotent, lỗi không chặn)."""
    try:
        existing = set((client.get_collection(collection_name).payload_schema or {}).keys())
    except Exception:
        existing = set()
    for field in PAYLOAD_INDEX_FIELDS:
        if field in existing:
            continue
        try:
            with warnings.catch_warnings():
                # qdrant-client local mode (test) cảnh báo payload index không có tác dụng.
                warnings.simplefilter("ignore")
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                    wait=True,
                )
        except Exception as exc:
            logger.warning("Không tạo được payload index %s.%s: %s", collection_name, field, exc)


def create_hybrid_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    """Tạo collection định dạng hybrid: dense COSINE + sparse IDF + payload index."""
    logger.info("Creating hybrid Qdrant collection '%s' (dense dim=%s + sparse IDF)",
                collection_name, vector_size)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE)},
        sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
    )
    ensure_payload_indexes(client, collection_name)


def point_alias(client: QdrantClient, alias: str, physical: str) -> str | None:
    """Trỏ alias *alias* sang collection *physical*. Trả về collection vật lý alias trỏ trước đó.

    - alias đã tồn tại: xóa + tạo alias trong CÙNG một lệnh update_collection_aliases
      (Qdrant áp dụng nguyên tử → truy vấn không bao giờ thấy alias trống).
    - Có collection THẬT tên *alias* (tạo trước blue/green): xóa nó ngay trước khi tạo alias
      (Qdrant không cho alias trùng tên collection) — cửa sổ trống chỉ giữa hai lệnh.
    """
    previous = _alias_map(client).get(alias)
    operations: list[Any] = []
    if previous is not None:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
    elif client.collection_exists(alias):
        logger.warning("Migrate blue/green: xóa collection thật '%s' để thay bằng alias → '%s'",
                       alias, physical)
        client.delete_collection(alias)
    operations.append(CreateAliasOperation(create_alias=CreateAlias(collection_name=physical, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=operations)
    return previous


def drop_index(client: QdrantClient, name: str) -> None:
    """Xóa index *name*: alias + collection vật lý của nó, hoặc collection thật cùng tên."""
    previous = alias_target(client, name)
    if previous is not None:
        client.update_collection_aliases(
            change_aliases_operations=[DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=name))])
        client.delete_collection(previous)
    elif client.collection_exists(name):
        client.delete_collection(name)


def _cleanup_orphan_physicals(client: QdrantClient, collection_name: str) -> None:
    """Xóa collection vật lý `{collection}__v<ms>` mồ côi (reset trước đó bị kill giữa chừng).

    Gọi dưới khóa project nên không đụng collection của một reset đang chạy. Bỏ qua tên
    trùng collection của một project thật (project tên kiểu "crm__v123").
    """
    try:
        current = _alias_map(client).get(collection_name)
        names = [c.name for c in client.get_collections().collections]
    except Exception as exc:
        logger.debug("Bỏ qua dọn collection mồ côi: %s", exc)
        return
    real_projects = {get_collection_name(p) for p in get_projects()}
    for name in names:
        if name == current or name in real_projects or not _is_physical_of(collection_name, name):
            continue
        try:
            logger.warning("Xóa collection blue/green mồ côi: %s", name)
            client.delete_collection(name)
        except Exception as exc:
            logger.warning("Không xóa được collection mồ côi %s: %s", name, exc)


class _CollectionGate:
    """Tạo collection Qdrant đúng một lần với số chiều của batch embed THẬT đầu tiên.

    Không còn embed "health check": collection đã tồn tại → size đọc từ config
    (collection_vector_size); chưa tồn tại → batch embed xong ĐẦU TIÊN tạo collection ngay
    trước khi upsert. ensure() không có await bên trong nên các coroutine batch chạy đồng
    thời không thể chen ngang giữa bước kiểm tra và bước tạo; batch đầu lỗi thì batch thành
    công kế tiếp tạo collection.

    - Không-reset, chưa có index: tạo collection vật lý hybrid + alias `collection_name`.
    - Không-reset, đã có index: ghi vào alias/collection hiện có theo ĐÚNG định dạng của
      nó (*hybrid* False = collection cũ một vector không tên).
    - reset (blue/green): ghi vào collection vật lý MỚI (`target`), tạo ở batch thành
      công đầu tiên; _run_async_pipeline đổi alias khi mọi batch thành công.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int | None,
        *,
        reset: bool = False,
        hybrid: bool = True,
    ) -> None:
        self._client = client
        self.alias = collection_name
        self.reset = reset
        self.hybrid = True if reset else hybrid
        self._vector_size = None if reset else vector_size
        # Collection vật lý do lần ingest này tạo (None nếu chưa tạo).
        self.created: str | None = None
        # Tên dùng để upsert: collection vật lý mới (reset) hoặc alias/tên hiện có.
        self.target = physical_collection_name(collection_name) if reset else collection_name

    def ensure(self, dim: int) -> None:
        if self._vector_size is None:
            if self.reset:
                create_hybrid_collection(self._client, self.target, dim)
                self.created = self.target
            elif not index_exists(self._client, self.alias):
                physical = physical_collection_name(self.alias)
                create_hybrid_collection(self._client, physical, dim)
                self.created = physical
                point_alias(self._client, self.alias, physical)
                self.hybrid = True
            self._vector_size = dim
        elif dim != self._vector_size:
            # Lệch dimension → upsert chắc chắn hỏng; báo rõ nguyên nhân thay vì lỗi Qdrant mơ hồ.
            raise RuntimeError(
                f"Collection '{self.alias}' có vector dim={self._vector_size} nhưng "
                f"EMBEDDING_MODEL hiện tại sinh dim={dim} → EMBEDDING_MODEL đã thay đổi. "
                "Chạy POST /reset-ingest để dựng lại index."
            )


def _point_vector(gate: _CollectionGate, text: str, dense: list[float]) -> Any:
    """Vector của point theo định dạng collection: hybrid (dense + sparse) hoặc cũ (list)."""
    if not gate.hybrid:
        return dense
    indices, values = document_sparse(text)
    return {
        DENSE_VECTOR_NAME: dense,
        SPARSE_VECTOR_NAME: SparseVector(indices=indices, values=values),
    }


async def _embed_and_upsert_batch_async(
    http_client: httpx.AsyncClient,
    qdrant: AsyncQdrantClient,
    sem: asyncio.Semaphore,
    batch_no: int,
    total_batches: int,
    chunk_batch: list[Document],
    collection_name: str,
    project: str,
    gate: _CollectionGate,
) -> list[tuple]:
    """
    Embed một batch qua Ollama /api/embed rồi upsert vào Qdrant (gate.target).
    Semaphore giới hạn số batch chạy đồng thời = INGEST_EMBED_WORKERS.
    *gate* bảo đảm collection tồn tại (tạo theo số chiều vector thật) trước khi upsert.
    Văn bản embed = breadcrumb + chunk (embed_text_for); payload giữ chunk nguyên văn.
    """
    async with sem:
        texts = [embed_text_for(c) for c in chunk_batch]
        logger.info("Embed %s/%s: %s chunks...", batch_no, total_batches, len(texts))
        # R2: retry embed lúc ingest (trước đây chỉ query path của /ask mới retry OOM).
        vectors = None
        for _attempt in range(1, _INGEST_EMBED_RETRIES + 1):
            try:
                started = time.perf_counter()
                resp = await http_client.post(
                    f"{OLLAMA_BASE_URL}/api/embed",
                    json={"model": EMBEDDING_MODEL, "input": texts},
                )
                resp.raise_for_status()
                embeddings = resp.json()["embeddings"]
                # Số vector phải khớp số chunk: zip() bên dưới cắt im lặng → chunk thiếu
                # vector bị coi như đã upsert, bước dọn F11 xóa bản cũ của nó → index thủng.
                # Coi là batch lỗi (retry như lỗi HTTP) — không bao giờ chạm tới gate/dọn.
                if len(embeddings) != len(texts):
                    raise ValueError(
                        f"Ollama /api/embed trả {len(embeddings)} vector cho {len(texts)} chunk"
                    )
                rag_metrics.EMBED_LATENCY.labels(kind="ingest").observe(time.perf_counter() - started)
                vectors = embeddings
                break
            except Exception as exc:
                if _attempt >= _INGEST_EMBED_RETRIES:
                    raise
                _wait = 2.0 * _attempt
                logger.warning(
                    "Embed batch %s/%s thất bại (lần %s/%s) — retry sau %.1fs: %s",
                    batch_no, total_batches, _attempt, _INGEST_EMBED_RETRIES, _wait, exc,
                )
                await asyncio.sleep(_wait)
        assert vectors is not None  # vòng lặp trên hoặc gán vectors hoặc raise
        if vectors:
            gate.ensure(len(vectors[0]))

        _now = datetime.now(timezone.utc).isoformat()
        points = [
            PointStruct(
                id=make_point_id(chunk),
                vector=_point_vector(gate, text, vector),
                payload={
                    **chunk.metadata,
                    "page_content": chunk.page_content,
                    "project": project,
                    "module": _infer_module(
                        chunk.metadata.get("relative_path", ""), project
                    ),
                    "doc_type": _infer_doc_type(
                        chunk.metadata.get("source_file", ""),
                        chunk.metadata.get("relative_path", ""),
                    ),
                    "chunk_type": _infer_chunk_type(chunk.page_content),
                    # A6: trước đây hardcode "vi" cho mọi chunk (gây hiểu nhầm và mâu
                    # thuẫn docstring). Dùng file_type thực tế làm nhãn thay thế.
                    "language": chunk.metadata.get("file_type", "text"),
                    "status": "active",
                    "created_at": _now,
                },
            )
            for chunk, text, vector in zip(chunk_batch, texts, vectors)
        ]

        await qdrant.upsert(collection_name=gate.target, points=points, wait=True)
        logger.info("Upsert done %s/%s | %s chunks", batch_no, total_batches, len(points))
        return [(c, str(p.id)) for c, p in zip(chunk_batch, points)]


# F11: số point mỗi trang khi scroll/xóa point cũ.
_STALE_PAGE_SIZE: int = 1000


def _delete_stale_points(client: QdrantClient, collection_name: str, keep_ids: set[str]) -> list[str]:
    """F11 — xóa các point KHÔNG thuộc lần ingest hiện tại (dùng cho ingest không-reset).

    Point ID = UUID5(relative_path, loader_index, chunk_index, content_hash, embedding_model)
    nên chunk đã sửa, file đã xóa/đổi tên hay vector của model cũ đều có ID nằm ngoài
    *keep_ids* → bị xóa; chunk không đổi giữ nguyên ID → không bị động tới.
    Gom đủ danh sách ID trước rồi mới xóa (không xóa khi đang scroll). Trả về các ID đã xóa.
    """
    stale: list[str] = []
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=collection_name,
            limit=_STALE_PAGE_SIZE,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        stale.extend(str(r.id) for r in records if str(r.id) not in keep_ids)
        if offset is None:
            break
    for start in range(0, len(stale), _STALE_PAGE_SIZE):
        page: list[ExtendedPointId] = [*stale[start: start + _STALE_PAGE_SIZE]]
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=page),
            wait=True,
        )
    return stale


def _existing_point_ids(client: QdrantClient, collection_name: str, ids: list[str]) -> set[str]:
    """Ingest tăng dần — trả về các ID trong *ids* ĐÃ có trong collection.

    retrieve theo trang _STALE_PAGE_SIZE ID, không lấy payload/vector (chỉ cần biết tồn
    tại). Point ID tất định theo nội dung + embedding model nên ID đã có ⇒ vector đã có
    đúng cho chunk đó → không cần embed lại.
    """
    found: set[str] = set()
    for start in range(0, len(ids), _STALE_PAGE_SIZE):
        page: list[ExtendedPointId] = [*ids[start: start + _STALE_PAGE_SIZE]]
        records = client.retrieve(
            collection_name=collection_name,
            ids=page,
            with_payload=False,
            with_vectors=False,
        )
        found.update(str(r.id) for r in records)
    return found


@dataclass
class _PipelineResult:
    """Kết quả _run_async_pipeline cho một project."""

    # ID point của MỌI chunk hiện tại (mới + không đổi) — tập giữ lại khi dọn point cũ.
    all_ids: list[str]
    # (chunk, point_id) vừa embed + upsert ở lần ingest này (chunk mới/đã sửa).
    upserted: list[tuple]
    # (chunk, point_id) đã có sẵn trong Qdrant — không embed lại.
    unchanged: list[tuple]
    points_count: int
    # ID point cũ đã xóa — None nếu KHÔNG chạy bước dọn (reset=True hoặc có batch lỗi).
    stale_ids: list[str] | None
    failed_batches: int = 0
    batch_error: str | None = None
    # reset=True và index ĐÃ được thay (blue/green: mọi batch thành công → alias trỏ sang
    # collection mới; hoặc project không còn chunk nào → index bị xóa) → graph Neo4j cũng
    # xóa/dựng lại cho khớp. False khi reset bị hủy (có batch lỗi) → index + graph cũ giữ
    # nguyên và chunk "upserted" (đã vào collection mới bị xóa) KHÔNG còn trong Qdrant.
    reset_applied: bool = False
    # Định dạng index sau ingest: True = hybrid (dense + sparse), False = cũ (dense không tên).
    hybrid: bool = True


async def _run_async_pipeline(
    chunks: list[Document],
    collection_name: str,
    project: str,
    reset: bool,
) -> _PipelineResult:
    """
    Async embed + upsert pipeline: INGEST_EMBED_WORKERS batch chạy đồng thời.

      • Ingest không-reset: tra các point_id hiện tại đã có trong collection
        (_existing_point_ids) → chỉ embed + upsert chunk có ID mới; chunk không đổi
        được bỏ qua. Không có chunk mới → không tạo HTTP client, không gọi Ollama.
        Ghi đúng định dạng của index hiện có (hybrid hoặc cũ); đảm bảo payload index (M6).
      • reset=True (blue/green, M5): embed toàn bộ vào collection vật lý MỚI; chỉ khi MỌI
        batch thành công mới trỏ alias sang nó rồi xóa collection cũ. Có batch lỗi → xóa
        collection mới, index cũ GIỮ NGUYÊN (reset_applied=False).
      • Không còn embed "health check": vector size đọc từ config collection có sẵn,
        hoặc lấy từ batch embed thật đầu tiên khi phải tạo collection (_CollectionGate).
      • asyncio.gather gửi tất cả batch; Semaphore giới hạn = INGEST_EMBED_WORKERS.
    """
    pairs = [(chunk, make_point_id(chunk)) for chunk in chunks]
    all_ids = [pid for _, pid in pairs]

    sync_client = QdrantClient(url=QDRANT_URL)

    # reset=True: KHÔNG đọc vector size / ID cũ — index sẽ dựng lại, thường chính vì
    # EMBEDDING_MODEL đổi số chiều (đọc size cũ sẽ làm gate báo lệch dimension oan).
    vector_size: int | None = None
    hybrid = True
    existing_ids: set[str] = set()
    if reset:
        _cleanup_orphan_physicals(sync_client, collection_name)
    elif index_exists(sync_client, collection_name):
        vector_size = collection_vector_size(sync_client, collection_name)
        hybrid = collection_is_hybrid(sync_client, collection_name)
        if not hybrid:
            logger.warning(
                "Collection '%s' dùng định dạng CŨ (một vector dense không tên) → ingest tiếp "
                "theo định dạng cũ, truy vấn chỉ-dense. Chạy POST /reset-ingest để bật hybrid.",
                collection_name,
            )
        ensure_payload_indexes(sync_client, collection_name)
        existing_ids = _existing_point_ids(sync_client, collection_name, all_ids)

    new_chunks = [chunk for chunk, pid in pairs if pid not in existing_ids]
    unchanged = [(chunk, pid) for chunk, pid in pairs if pid in existing_ids]
    logger.info(
        "Ingest project=%s: %d chunk mới/đã sửa cần embed, %d chunk không đổi (bỏ qua embed).",
        project, len(new_chunks), len(unchanged),
    )

    results: list[list[tuple] | BaseException] = []
    total_batches = 0
    gate = _CollectionGate(sync_client, collection_name, vector_size, reset=reset, hybrid=hybrid)
    if new_chunks:
        # read = RAG_TIMEOUT (trước đây hardcode 600 nên RAG_TIMEOUT không có tác dụng lúc ingest).
        timeout = httpx.Timeout(connect=10.0, read=_EMBED_HTTP_TIMEOUT, write=60.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as http_client:
            qdrant = AsyncQdrantClient(url=QDRANT_URL)
            sem = asyncio.Semaphore(INGEST_EMBED_WORKERS)
            chunk_batches = list(batched(new_chunks, UPSERT_BATCH_SIZE))
            total_batches = len(chunk_batches)

            logger.info(
                "Async pipeline: %s batches, batch_size=%s, concurrency=%s",
                total_batches, UPSERT_BATCH_SIZE, INGEST_EMBED_WORKERS,
            )

            tasks = [
                _embed_and_upsert_batch_async(
                    http_client, qdrant, sem,
                    i + 1, total_batches, batch,
                    collection_name, project, gate,
                )
                for i, batch in enumerate(chunk_batches)
            ]
            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                await qdrant.close()

    # R1: một batch lỗi KHÔNG làm hỏng cả project ingest (không-reset): bỏ qua batch lỗi,
    # các batch thành công vẫn được upsert. BaseException (không chỉ Exception): gather
    # (return_exceptions=True) trả cả CancelledError.
    failed = [r for r in results if isinstance(r, BaseException)]
    if failed:
        logger.error(
            "Ingest project=%s: %d/%d batch thất bại. Lỗi đầu tiên: %s",
            project, len(failed), total_batches, failed[0],
        )
    upserted: list[tuple] = [
        pair for r in results if not isinstance(r, BaseException) for pair in r
    ]
    rag_metrics.INGEST_BATCHES.labels(status="ok").inc(len(results) - len(failed))
    rag_metrics.INGEST_BATCHES.labels(status="failed").inc(len(failed))

    reset_applied = False
    if reset:
        if not new_chunks:
            # Project không còn chunk nào → không có gì để dựng: xóa index cũ như trước.
            drop_index(sync_client, collection_name)
            reset_applied = True
        elif not failed and gate.created is not None:
            try:
                previous = point_alias(sync_client, collection_name, gate.created)
            except Exception:
                _delete_quietly(sync_client, gate.created)
                raise
            if previous is not None and previous != gate.created:
                _delete_quietly(sync_client, previous)
            reset_applied = True
            logger.info("Reset project=%s: alias '%s' → '%s' (blue/green).",
                        project, collection_name, gate.created)
        else:
            if gate.created is not None:
                _delete_quietly(sync_client, gate.created)
            rag_metrics.INGEST_FAILURES.labels(project=project, kind="reset_aborted").inc()
            logger.warning(
                "Reset project=%s bị HỦY (%d/%d batch lỗi) → GIỮ NGUYÊN index cũ '%s'.",
                project, len(failed), total_batches, collection_name,
            )
            upserted = []  # đã nằm trong collection mới vừa bị xóa

    collection_exists = index_exists(sync_client, collection_name)

    # F11: upsert không bao giờ xóa point của chunk đã sửa/file đã xóa → dọn sau khi
    # upsert xong. Chỉ dọn khi MỌI batch thành công: nếu có batch lỗi, phiên bản mới
    # của chunk đó chưa vào Qdrant — giữ bản cũ còn hơn làm thủng index.
    # Tập giữ lại = MỌI chunk hiện tại (mới + không đổi).
    stale_ids: list[str] | None = None
    if not reset:
        if failed:
            logger.warning(
                "Ingest project=%s: bỏ qua dọn point cũ vì có batch lỗi — chạy lại /ingest sau.",
                project,
            )
        elif not collection_exists:
            stale_ids = []  # không có collection → không có point cũ nào để dọn
        else:
            stale_ids = _delete_stale_points(sync_client, collection_name, set(all_ids))
            if stale_ids:
                logger.info("Ingest project=%s: đã xóa %d point cũ (chunk đã sửa/xóa).",
                            project, len(stale_ids))

    points_count = (
        sync_client.count(collection_name=collection_name, exact=True).count
        if collection_exists else 0
    )
    return _PipelineResult(
        all_ids=all_ids,
        upserted=upserted,
        unchanged=unchanged,
        points_count=points_count,
        stale_ids=stale_ids,
        failed_batches=len(failed),
        batch_error=f"{type(failed[0]).__name__}: {failed[0]}" if failed else None,
        reset_applied=reset_applied,
        hybrid=collection_is_hybrid(sync_client, collection_name) if collection_exists else gate.hybrid,
    )


def _delete_quietly(client: QdrantClient, collection_name: str) -> None:
    try:
        client.delete_collection(collection_name)
    except Exception as exc:
        logger.warning("Không xóa được collection %s (sẽ dọn ở lần reset sau): %s", collection_name, exc)


# ── Helpers suy luận metadata chunk ──────────────────────────────────────────

# R5: pattern suy luận doc_type, khớp trên chuỗi đã chuẩn hóa ('_' và '-' → khoảng
# trắng) nên bắt được cả tên file underscore/prose như "08_API_Specification.md",
# "07_Data_Model_ERD.md", "05_RBAC_Permissions_Matrix.md" — trước đây các pattern
# yêu cầu hyphen nên gần như luôn rơi về 'document'. Pattern đặt từ cụ thể → tổng quát.
_DOC_TYPE_REGEXES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bprd\b|product requirement"),                        "prd"),
    (re.compile(r"\bbrd\b|business requirement"),                       "brd"),
    (re.compile(r"\bsrs\b|software requirement"),                       "srs"),
    (re.compile(r"\bapi\b|api specification|api spec"),                 "api"),
    (re.compile(r"\berd\b|data model|entity relationship"),            "data-model"),
    (re.compile(r"\brbac\b|permission|role matrix|access control"),     "rbac"),
    (re.compile(r"\bschema\b|\bddl\b"),                                 "schema"),
    (re.compile(r"architecture|\bc4\b|tech stack|technical design"),    "architecture"),
    (re.compile(r"user stor|acceptance criteria|backlog"),             "user-stories"),
    (re.compile(r"\bqa\b|test strateg|test case|test plan|\buat\b"),    "test"),
    (re.compile(r"security|privacy|compliance|hardening|\bgdpr\b|owasp"), "security"),
    (re.compile(r"devops|operations|\bci/cd\b|ci cd|deployment"),       "devops"),
    (re.compile(r"roadmap|release|milestone"),                         "roadmap"),
    (re.compile(r"analytic|reporting|\bkpi\b|dashboard"),               "analytics"),
    (re.compile(r"glossary|terminology"),                              "glossary"),
    (re.compile(r"\bux\b|sitemap|wireframe|user flow|design system"),   "ux"),
    (re.compile(r"product brief|one page|\boverview\b|\bvision\b"),     "brief"),
    (re.compile(r"\bauth\b|authentication|\bjwt\b"),                    "auth"),
    (re.compile(r"billing|payment|invoice|subscription"),              "billing"),
    (re.compile(r"marketplace"),                                       "marketplace"),
    (re.compile(r"partner"),                                           "partner"),
    (re.compile(r"meeting"),                                           "meeting-notes"),
]


def _infer_module(relative_path: str, project: str) -> str:
    """
    Trích xuất tên module từ cấu trúc thư mục tương đối với project dir.
    module/file.md            → trả về module (thư mục cấp một).
    module/subdir/file.md     → trả về module (thư mục cấp một).
    file.md (phẳng)           → trả về project.
    """
    parts = Path(relative_path).parts
    if len(parts) >= 2 and not Path(parts[0]).suffix:
        return parts[0]
    return project


def _infer_doc_type(source_file: str, relative_path: str) -> str:
    """Suy luận loại tài liệu (prd, srs, api, data-model, rbac, security...) từ tên
    file và đường dẫn.

    R5: chuẩn hóa '_' và '-' thành khoảng trắng rồi collapse whitespace trước khi khớp
    word-boundary regex — bắt được tên file underscore/prose mà phiên bản cũ bỏ sót.
    """
    combined = re.sub(r"[_\-]+", " ", (source_file + " " + relative_path).lower())
    combined = re.sub(r"\s+", " ", combined)
    for pat, doc_type in _DOC_TYPE_REGEXES:
        if pat.search(combined):
            return doc_type
    return "document"


def _infer_chunk_type(content: str) -> str:
    """
    Heuristic phân loại chunk theo nội dung:
      table     — nhiều dòng chứa ký tự |
      code      — dòng đầu bắt đầu bằng ký hiệu code
      paragraph — mặc định
    """
    lines = [ln for ln in content.strip().splitlines() if ln.strip()]
    if not lines:
        return "paragraph"
    pipe_lines = sum(1 for ln in lines if "|" in ln)
    if pipe_lines >= 2 and pipe_lines / len(lines) > 0.4:
        return "table"
    code_starters = (
        "```", "    ", "\t",
        "def ", "class ", "function ", "import ", "from ",
        "const ", "var ", "let ", "public ", "private ",
        "SELECT ", "INSERT ", "UPDATE ", "CREATE ",
    )
    if any(lines[0].startswith(s) for s in code_starters):
        return "code"
    indented = sum(1 for ln in lines if ln.startswith(("    ", "\t")))
    if len(lines) >= 3 and indented / len(lines) > 0.5:
        return "code"
    return "paragraph"


def _plan_graph_writes(
    graph_module: ModuleType,
    project: str,
    pairs: list[tuple],
    reset: bool,
) -> tuple[list[tuple], list[tuple]]:
    """Ingest tăng dần cho Neo4j — trả về (pairs cần ghi, pairs mới cần trích xuất thực thể).

    - reset=True: graph của project vừa bị xóa (chỉ khi Qdrant đã dựng lại —
      _PipelineResult.reset_applied) → ghi + trích xuất toàn bộ chunk đã vào Qdrant.
      Không batch embed nào thành công thì reset_applied=False (graph cũ không bị xóa) và
      *pairs* rỗng → không ghi gì, graph cũ giữ nguyên.
    - Không-reset: hỏi Neo4j chunk hiện tại nào ĐÃ có node (existing_chunk_ids). Chunk
      thiếu là chunk mới/đã sửa — hoặc mọi chunk khi project chưa có graph (vd. vừa bật
      GRAPH_ENABLED) hay graph dở dang do lần ingest trước lỗi → dựng bù đủ. Chỉ chunk
      thiếu được trích xuất thực thể; chunk đã có giữ nguyên node + MENTIONS.
    - save_project_graph chỉ nối NEXT_CHUNK giữa các pair được truyền vào (nhóm theo
      tài liệu) → với file có chunk thiếu, ghi lại CẢ chunk không đổi của file đó
      (MERGE idempotent) để chuỗi NEXT_CHUNK không đứt quanh chunk mới. File không có
      chunk thiếu không được ghi lại.
    """
    if reset:
        return pairs, pairs
    existing = graph_module.existing_chunk_ids(project, [pid for _, pid in pairs])
    missing = [(chunk, pid) for chunk, pid in pairs if pid not in existing]
    touched = {_doc_key(chunk) for chunk, _ in missing}
    to_write = [
        (chunk, pid) for chunk, pid in pairs
        if _doc_key(chunk) in touched
    ]
    return to_write, missing


# ── Khóa theo project (M5) ────────────────────────────────────────────────────────

class ProjectBusyError(RuntimeError):
    """Project đang được ingest bởi một request/job khác — API trả HTTP 409."""


_PROJECT_LOCKS: dict[str, threading.Lock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()


def _project_lock(project: str) -> threading.Lock:
    with _PROJECT_LOCKS_GUARD:
        return _PROJECT_LOCKS.setdefault(project, threading.Lock())


def is_project_busy(project: str) -> bool:
    """True nếu project đang được ingest (dùng để trả 409 sớm trước khi xếp job nền)."""
    return _project_lock(project).locked()


def _ingest_project(project: str, reset: bool = False) -> dict:
    # F6: kiểm tra tên project TRƯỚC mọi thao tác filesystem/Qdrant/Neo4j.
    project_dir = str(project_dir_for(project))
    lock = _project_lock(project)
    # Không chờ: ingest thứ hai của cùng project chen vào giữa (đặc biệt reset blue/green
    # + dọn point cũ) sẽ làm hỏng index → báo bận để client thử lại sau.
    if not lock.acquire(blocking=False):
        raise ProjectBusyError(
            f"Project '{project}' đang được ingest bởi một request khác — thử lại sau khi xong "
            "(xem GET /ingest/jobs/{job_id} nếu đã chạy nền)."
        )
    try:
        return _ingest_project_locked(project, project_dir, reset)
    except Exception:
        rag_metrics.INGEST_FAILURES.labels(project=project, kind="error").inc()
        raise
    finally:
        lock.release()


def _ingest_project_locked(project: str, project_dir: str, reset: bool) -> dict:
    collection_name = get_collection_name(project)

    logger.info("Ingesting project '%s' → collection '%s'",
                project, collection_name)
    logger.info("Reset mode: %s | dir: %s", reset, project_dir)

    docs = load_documents(project_dir)

    if not docs:
        return {
            "project": project,
            "collection": collection_name,
            "status": "empty",
            "message": f"No supported files found in {project_dir}",
            "documents": 0,
            "chunks": 0,
        }

    chunks = split_documents(docs)
    for chunk in chunks:
        # Module cho Chunk node Neo4j (graph enrichment lọc theo module); payload Qdrant
        # vẫn tính module riêng như trước nên giá trị luôn khớp.
        chunk.metadata["module"] = _infer_module(chunk.metadata.get("relative_path", ""), project)

    # Async pipeline: embed + upsert INGEST_EMBED_WORKERS batch đồng thời (chỉ chunk mới
    # khi không-reset).
    result = asyncio.run(
        _run_async_pipeline(chunks, collection_name, project, reset)
    )
    logger.info(
        "Project '%s' done. Points: %s | upserted: %s | không đổi: %s",
        project, result.points_count, len(result.upserted), len(result.unchanged),
    )
    rag_metrics.INGEST_CHUNKS.labels(project=project, result="upserted").inc(len(result.upserted))
    rag_metrics.INGEST_CHUNKS.labels(project=project, result="skipped_unchanged").inc(len(result.unchanged))
    rag_metrics.INGEST_CHUNKS.labels(project=project, result="stale_removed").inc(len(result.stale_ids or []))

    # ── Tích hợp Neo4j graph ──────────────────────────────────────────────────
    graph_chunks_saved = 0
    if GRAPH_ENABLED and _graph_module is not None:
        # reset: xóa graph cũ SAU pipeline và chỉ khi Qdrant thật sự đã dựng lại.
        if reset and result.reset_applied:
            try:
                _graph_module.delete_project_graph(project)
            except Exception as exc:
                logger.warning("Graph delete failed (non-fatal): %s", exc)
        elif reset:
            logger.warning(
                "Reset project=%s bị hủy → giữ nguyên graph Neo4j.", project,
            )
        if not reset or result.reset_applied:
            try:
                _graph_module.setup_schema()
                # Chỉ chunk ĐANG có trong Qdrant (không đổi + vừa upsert thành công) mới được
                # phản chiếu sang Neo4j — chunk của batch lỗi chưa có vector thì chưa ghi.
                graph_pairs, new_graph_pairs = _plan_graph_writes(
                    _graph_module, project, result.unchanged + result.upserted, reset)
                graph_chunks_saved = _graph_module.save_project_graph(
                    project, graph_pairs)
                # F11: Qdrant vừa dọn point cũ → xóa Chunk/Document/Entity tương ứng.
                # Tập giữ lại = MỌI chunk hiện tại (mới + không đổi).
                if result.stale_ids is not None:
                    _graph_module.delete_stale_chunks(project, result.all_ids)

                if GRAPH_ENTITY_EXTRACTION and CHAT_MODEL and new_graph_pairs:
                    logger.info(
                        "Entity extraction enabled for project '%s' (%d chunk mới)",
                        project, len(new_graph_pairs))
                    # M4: cửa sổ ~6000 ký tự phủ TOÀN BỘ tài liệu, gán thực thể theo ranh
                    # giới từ. Chỉ chunk mới: chunk không đổi giữ nguyên MENTIONS đã có.
                    tagged = _extract_and_save_entities(_graph_module, project, new_graph_pairs)
                    logger.info(
                        "Entity extraction complete for project '%s' (%d chunk có thực thể)",
                        project, tagged)
            except Exception as exc:
                logger.warning("Graph integration failed (non-fatal): %s", exc)

    out: dict[str, Any] = {
        "project": project,
        "collection": collection_name,
        "status": "ok",
        "documents": len(docs),
        "chunks": len(chunks),
        # Số chunk vừa embed + upsert (mới/đã sửa). Ingest lại khi không có gì đổi → 0.
        "upserted": len(result.upserted),
        # Số chunk đã có sẵn trong Qdrant (cùng point_id) → bỏ qua, không embed lại.
        "skipped_unchanged": len(result.unchanged),
        # R1: số batch embed/upsert lỗi + lỗi đầu tiên để thấy ngay nguyên nhân.
        "failed_batches": result.failed_batches,
        "batch_error": result.batch_error,
        "points_count": result.points_count,
        "graph_chunks_saved": graph_chunks_saved,
        # F11: số point cũ (chunk đã sửa/xóa) đã bị xóa khỏi Qdrant ở lần ingest này.
        "stale_removed": len(result.stale_ids or []),
        "idempotent": True,
        "reset": reset,
        # M2: "hybrid" (dense + sparse) | "legacy" (dense không tên — cần /reset-ingest).
        "index_format": "hybrid" if result.hybrid else "legacy",
    }
    if reset:
        # M5: False = reset bị hủy (có batch lỗi) → index cũ giữ nguyên.
        out["reset_applied"] = result.reset_applied
        if not result.reset_applied:
            out["message"] = "Reset bị hủy vì có batch lỗi — index cũ được giữ nguyên (xem batch_error)."
    return out


def ingest(project: str | None = None, reset: bool = False) -> dict:
    """
    Ingest tài liệu vào Qdrant.
    - project=None  → ingest TẤT CẢ thư mục project con trong RAW_DATA_DIR (project đang
      bận được bỏ qua với status "busy").
    - project="foo" → chỉ ingest data/raw/foo/ vào collection yan_raw_docs__foo
      (raise ProjectBusyError nếu foo đang được ingest).
    """
    if project is not None:
        return _ingest_project(project, reset=reset)

    projects = get_projects()
    if not projects:
        return {
            "status": "empty",
            "message": (
                f"No project subdirectories found in {RAW_DATA_DIR}. "
                "Create subdirectories like data/raw/auth/, data/raw/marketplace/, etc."
            ),
            "projects": {},
        }

    logger.info("Ingesting %s project(s): %s", len(projects), projects)

    results: dict = {}
    for proj in projects:
        try:
            results[proj] = _ingest_project(proj, reset=reset)
        except ProjectBusyError as exc:
            results[proj] = {"project": proj, "status": "busy", "message": str(exc)}

    return {
        "status": "ok",
        "projects_ingested": [p for p, r in results.items() if r.get("status") != "busy"],
        "projects_busy": [p for p, r in results.items() if r.get("status") == "busy"],
        "total_documents": sum(r.get("documents", 0) for r in results.values()),
        "total_chunks": sum(r.get("chunks", 0) for r in results.values()),
        "total_upserted": sum(r.get("upserted", 0) for r in results.values()),
        "total_skipped_unchanged": sum(r.get("skipped_unchanged", 0) for r in results.values()),
        "reset": reset,
        "details": results,
    }
