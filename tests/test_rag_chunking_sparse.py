"""M2 (tokenizer thưa), M3 (chunking), M4 (trích xuất thực thể theo cửa sổ), M6 (payload index)."""

import types

import pytest

ingest = pytest.importorskip("ingest")
rag_sparse = pytest.importorskip("rag_sparse")
qdrant_client = pytest.importorskip("qdrant_client")
from langchain_core.documents import Document  # noqa: E402

# ── Tokenizer thưa (M2) ─────────────────────────────────────────────────────

def test_tokenize_splits_identifiers_into_pieces():
    terms = rag_sparse.tokenize("Call UserService.findById(tenant_id) on HTTPServer")
    for t in ("userservice.findbyid", "userservice", "findbyid", "find", "by", "user", "service",
              "tenant_id", "tenant", "id", "httpserver", "http", "server", "call"):
        assert t in terms, t
    assert "on" in terms and all(t == t.casefold() for t in terms)


def test_tokenize_vietnamese_keeps_diacritics_and_adds_ascii_variant():
    terms = rag_sparse.tokenize("Người dùng đăng nhập")
    assert {"người", "dùng", "đăng", "nhập"} <= set(terms)
    assert {"nguoi", "dung", "dang", "nhap"} <= set(terms)
    # Câu hỏi không dấu chia sẻ term với tài liệu có dấu.
    q_idx, _ = rag_sparse.query_sparse("nguoi dung")
    d_idx, _ = rag_sparse.document_sparse("Người dùng đăng nhập")
    assert set(q_idx) <= set(d_idx)


def test_tokenize_nfc_and_nfd_are_identical():
    import unicodedata

    text = "Quản lý người dùng"
    assert rag_sparse.tokenize(unicodedata.normalize("NFD", text)) == rag_sparse.tokenize(text)


def test_versions_and_numbers():
    terms = rag_sparse.tokenize("release v1.2.3 fixes error 404 and x")
    assert "v1.2.3" in terms and "404" in terms and "x" not in terms


def test_term_id_is_stable_32bit():
    # Giá trị cố định: không phụ thuộc PYTHONHASHSEED / tiến trình.
    tid = rag_sparse.term_id("tenant_id")
    assert 0 <= tid < 2**32 and tid == rag_sparse.term_id("tenant_id")
    assert rag_sparse.term_id("a") != rag_sparse.term_id("b")
    import hashlib

    assert tid == int.from_bytes(hashlib.blake2b(b"tenant_id", digest_size=4).digest(), "little")


def test_document_sparse_uses_saturated_tf_and_query_uses_unit_weights():
    idx, vals = rag_sparse.document_sparse("token token token other")
    weights = dict(zip(idx, vals))
    assert weights[rag_sparse.term_id("token")] == pytest.approx(3 * 2.2 / (3 + 1.2))
    assert weights[rag_sparse.term_id("other")] == pytest.approx(1.0)
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    q_idx, q_vals = rag_sparse.query_sparse("token token other")
    assert sorted(q_idx) == sorted({rag_sparse.term_id("token"), rag_sparse.term_id("other")})
    assert set(q_vals) == {1.0}
    assert rag_sparse.document_sparse("") == ([], [])


# ── Chunking (M3) ───────────────────────────────────────────────────────────

def _doc(text, rel, ft):
    return Document(page_content=text, metadata={"relative_path": rel, "source_file": rel.rsplit("/", 1)[-1],
                                                 "file_type": ft, "loader_index": 0})


def test_markdown_sections_breadcrumb_and_fence(monkeypatch):
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 1000)
    monkeypatch.setattr(ingest, "CHUNK_OVERLAP", 0)
    md = (
        "Intro line.\n\n"
        "# Guide\n"
        "## Install\n"
        "Run the installer.\n\n"
        "```bash\n# not a heading\npip install x\n```\n"
        "## Usage\n"
        "Use it.\n"
        "### Advanced\n"
        "Deep stuff.\n"
        "# Other\n"
        "Bye.\n"
    )
    chunks = ingest.split_documents([_doc(md, "docs/guide.md", "md")])
    sections = [c.metadata["section"] for c in chunks]
    assert sections == [
        "docs/guide.md",
        "docs/guide.md › Guide › Install",
        "docs/guide.md › Guide › Usage",
        "docs/guide.md › Guide › Usage › Advanced",
        "docs/guide.md › Other",
    ]
    install = chunks[1].page_content
    assert install.startswith("# Guide\n## Install\n") and "# not a heading" in install
    assert "\n\n```bash" in install  # dòng trống giữ nguyên văn
    # Văn bản embed = breadcrumb + chunk; payload page_content giữ nguyên chunk.
    assert ingest.embed_text_for(chunks[1]) == f"docs/guide.md › Guide › Install\n\n{install}"
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2, 3, 4]


def test_markdown_long_section_is_length_split_with_same_breadcrumb(monkeypatch):
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 80)
    monkeypatch.setattr(ingest, "CHUNK_OVERLAP", 0)
    body = "\n\n".join(f"Paragraph {i} " + "word " * 10 for i in range(6))
    chunks = ingest.split_documents([_doc(f"# Big\n{body}\n", "a.md", "md")])
    assert len(chunks) > 2 and {c.metadata["section"] for c in chunks} == {"a.md › Big"}
    assert all(len(c.page_content) <= 80 for c in chunks)


def test_code_files_use_language_splitter(monkeypatch):
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 120)
    monkeypatch.setattr(ingest, "CHUNK_OVERLAP", 0)
    code = "\n".join(
        f"def func_{i}(x):\n    value = x + {i}\n    return value * 2\n\n" for i in range(4)
    )
    chunks = ingest.split_documents([_doc(code, "src/m.py", "py")])
    assert len(chunks) >= 2
    assert all(c.page_content.lstrip().startswith("def func_") for c in chunks)
    assert {c.metadata["section"] for c in chunks} == {"src/m.py"}
    for ft in ("js", "ts", "tsx", "jsx", "java", "go", "rs", "cs"):
        assert ft in ingest._CODE_LANGUAGES


def test_sql_and_shell_fall_back_to_default_splitter(monkeypatch):
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 1000)
    chunks = ingest.split_documents([_doc("SELECT 1;\n", "q.sql", "sql")])
    assert [c.page_content for c in chunks] == ["SELECT 1;"]


def test_pdf_pages_are_merged_and_page_range_kept(monkeypatch):
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 120)
    monkeypatch.setattr(ingest, "CHUNK_OVERLAP", 0)
    pages = [
        Document(page_content=f"Page {i} " + ("lorem ipsum " * 6).strip(),
                 metadata={"relative_path": "spec.pdf", "source_file": "spec.pdf", "file_type": "pdf",
                           "page": i, "loader_index": i})
        for i in range(3)
    ]
    chunks = ingest.split_documents(list(reversed(pages)))
    assert all(c.metadata["loader_index"] == 0 and "page" not in c.metadata for c in chunks)
    assert chunks[0].metadata["page_start"] == 1
    assert chunks[-1].metadata["page_end"] == 3
    assert all(c.metadata["page_start"] <= c.metadata["page_end"] for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    # Có ít nhất một chunk vắt qua biên trang (gộp trang trước khi cắt).
    joined = [c for c in chunks if c.metadata["page_start"] != c.metadata["page_end"]]
    assert joined or len(chunks) == 3


def test_approx_tokens_and_token_length_unit(monkeypatch):
    assert ingest._approx_tokens("hello world") == 4  # ceil(5/4)*2
    assert ingest._approx_tokens("a, b.") == 4
    assert ingest._approx_tokens("") == 0
    monkeypatch.setattr(ingest, "CHUNK_LENGTH_UNIT", "tokens")
    monkeypatch.setattr(ingest, "CHUNK_SIZE", 20)
    monkeypatch.setattr(ingest, "CHUNK_OVERLAP", 0)
    text = " ".join(["abcdefgh"] * 40)  # 80 token ước lượng, 359 ký tự
    chunks = ingest.split_documents([_doc(text, "t.txt", "txt")])
    assert len(chunks) == 4 and all(ingest._approx_tokens(c.page_content) <= 20 for c in chunks)


def test_point_id_changes_with_section():
    a = _doc("same", "a.md", "md")
    a.metadata.update(chunk_index=0, content_hash="h", section="a.md › X", embedding_model="m")
    b = Document(page_content="same", metadata={**a.metadata, "section": "a.md › Y"})
    assert ingest.make_point_id(a) != ingest.make_point_id(b)


# ── Thực thể (M4) ───────────────────────────────────────────────────────────

def test_clean_entities_filters_short_stopwords_and_normalises():
    raw = [{"name": "  JWT   Token ", "type": "Concept"}, {"name": "jwt token"}, {"name": "API"},
           {"name": "UI"}, {"name": "---"}, "bad", {"name": "Billing Service", "type": None}]
    assert ingest._clean_entities(raw) == [
        {"name": "JWT Token", "type": "Concept"}, {"name": "Billing Service", "type": "Other"},
    ]
    assert ingest._clean_entities({"name": "x"}) == []
    assert ingest.entity_key(" JWT \n Token") == "jwt token"


def test_entities_matched_on_word_boundaries_only():
    ents = [{"name": "auth"}, {"name": "JWT Token"}, {"name": "user_id"}]
    assert ingest.entities_in_text(ents, "The author wrote it") == []
    assert ingest.entities_in_text(ents, "Use auth, then JWT\n token.") == [{"name": "auth"}, {"name": "JWT Token"}]
    assert ingest.entities_in_text(ents, "column user_ids") == []
    assert ingest.entities_in_text(ents, "column user_id.") == [{"name": "user_id"}]


def test_entity_extraction_covers_whole_document_in_windows(monkeypatch):
    monkeypatch.setattr(ingest, "_ENTITY_WINDOW_CHARS", 100)
    prompts = []

    class _LLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            names = [n for n in ("Alpha Engine", "Omega Queue", "API") if n in prompt]
            return types.SimpleNamespace(content=str([{"name": n, "type": "Component"} for n in names]).replace("'", '"'))

    saved = []
    graph = types.SimpleNamespace(save_entities=lambda pid, ents, project: saved.append((pid, [e["name"] for e in ents], project)))
    monkeypatch.setattr(ingest, "make_chat_model", lambda *a, **k: _LLM())
    monkeypatch.setattr(ingest, "CHAT_MODEL", "m")

    def chunk(i, text, rel="d.md"):
        return Document(page_content=text, metadata={"relative_path": rel, "chunk_index": i}), f"p{rel}{i}"

    filler = "x" * 60
    pairs = [
        chunk(0, f"Alpha Engine starts. {filler}"),
        chunk(1, f"Nothing here. {filler}"),
        chunk(2, f"Nothing again. {filler}"),
        chunk(3, f"Finally the Omega Queue and the API. {filler}"),
        chunk(0, "Alpha Engineering is unrelated.", rel="e.md"),
    ]
    tagged = ingest._extract_and_save_entities(graph, "crm", list(reversed(pairs)))
    assert len(prompts) >= 3  # nhiều cửa sổ — phủ tới chunk cuối
    assert any("Omega Queue" in p for p in prompts)
    assert saved == [("pd.md0", ["Alpha Engine"], "crm"), ("pd.md3", ["Omega Queue"], "crm")]
    assert tagged == 2


def test_entity_windows_respect_size_and_never_drop_chunks():
    pairs = [(Document(page_content="a" * n), i) for i, n in enumerate([4000, 3000, 2500, 9000, 10])]
    windows = ingest._entity_windows(pairs)
    assert [[pid for _, pid in w] for w in windows] == [[0], [1, 2], [3], [4]]


# ── Payload index (M6) ──────────────────────────────────────────────────────

def test_hybrid_collection_has_payload_indexes_and_ensure_is_idempotent():
    client = qdrant_client.QdrantClient(":memory:")
    calls = []
    real = client.create_payload_index
    client.create_payload_index = lambda **kw: calls.append(kw["field_name"]) or real(**kw)
    ingest.create_hybrid_collection(client, "c1", 4)
    assert sorted(calls) == ["doc_type", "module", "project"]
    assert ingest.collection_is_hybrid(client, "c1") and ingest.collection_vector_size(client, "c1") == 4
    info = client.get_collection("c1")
    assert info.config.params.sparse_vectors["sparse"].modifier.value == "idf"


def test_ensure_payload_indexes_skips_existing_and_survives_errors(caplog):
    class _Client:
        def __init__(self):
            self.created = []

        def get_collection(self, _name):
            return types.SimpleNamespace(payload_schema={"project": object()})

        def create_payload_index(self, **kw):
            if kw["field_name"] == "doc_type":
                raise RuntimeError("boom")
            self.created.append(kw["field_name"])

    c = _Client()
    ingest.ensure_payload_indexes(c, "coll")
    assert c.created == ["module"] and "doc_type" in caplog.text
