# rag-agent-platform

`rag-agent-platform` là nền tảng RAG và SDLC Agent cục bộ, vận hành hoàn toàn **offline** — không cần cloud, không cần API key bên ngoài. Toàn bộ pipeline từ LLM inference, vector search, graph enrichment, RAG, đến tự động hóa quy trình SDLC chạy trong một cụm Docker Compose trên máy local hoặc private server.

**Thành phần cốt lõi:** Ollama · Qdrant · Neo4j · RAG API · Agent API · Open WebUI · Watchtower · Deunhealth

---

## Mục lục

1. [Tổng quan rag-agent-platform](#1-tổng-quan-rag-agent-platform)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [SDLC Workflow — 15 bước](#3-sdlc-workflow--15-bước)
4. [Yêu cầu hệ thống](#4-yêu-cầu-hệ-thống)
5. [Cấu trúc thư mục](#5-cấu-trúc-thư-mục)
6. [Thiết lập từ đầu — hướng dẫn từng bước](#6-thiết-lập-từ-đầu--hướng-dẫn-từng-bước)
7. [Biến môi trường chi tiết](#7-biến-môi-trường-chi-tiết)
8. [Agent API — tài liệu đầy đủ](#8-agent-api--tài-liệu-đầy-đủ)
9. [RAG API — tài liệu đầy đủ](#9-rag-api--tài-liệu-đầy-đủ)
10. [Artifact System](#10-artifact-system)
11. [Clarifier Regen Loop](#11-clarifier-regen-loop)
12. [Episodic Memory Logging](#12-episodic-memory-logging)
13. [Open WebUI — Custom Tools](#13-open-webui--custom-tools)
14. [Neo4j — Graph Enrichment](#14-neo4j--graph-enrichment)
15. [Điều chỉnh model](#15-điều-chỉnh-model)
16. [Vận hành Docker](#16-vận-hành-docker)
17. [Troubleshooting](#17-troubleshooting)
18. [Danh mục URL dịch vụ](#18-danh-mục-url-dịch-vụ)
19. [Phát triển, test & CI](#19-phát-triển-test--ci)

---

## 1. Tổng quan rag-agent-platform

| Service | Image | Port (host) | Bind | Mục đích |
|---|---|---|---|---|
| `ollama` | `ollama/ollama:latest` | 11434 | `127.0.0.1` | LLM inference & embedding — chạy tất cả model AI |
| `qdrant` | `qdrant/qdrant:latest` | 6333 / 6334 | `127.0.0.1` | Vector database — lưu và tìm kiếm embedding (REST / gRPC) |
| `neo4j` | `neo4j:5-community` | 7474 / 7687 | `127.0.0.1` | Graph database — lưu quan hệ thực thể, tăng cường RAG |
| `rag-api` | build `./rag-api` | 8090 | `127.0.0.1` | FastAPI RAG service — ingest tài liệu và hỏi đáp AI |
| `agent-api` | build `./agent-api` | 8091 | `${BIND_ADDR}` | FastAPI SDLC Agent Orchestrator — 15 AI agents phân tích & sinh code |
| `open-webui` | `ghcr.io/open-webui/open-webui` | 8085 (`OPEN_WEBUI_PORT`) | `${BIND_ADDR}` | Giao diện chat kết nối Ollama & Qdrant |
| `watchtower` | `containrrr/watchtower` | 8080 (HTTP API) | `127.0.0.1` | Tự động pull & restart image có label `watchtower.enable=true` |
| `deunhealth` | `qmcgaw/deunhealth` | — | — | Khởi động lại container khi healthcheck thất bại liên tục (`network_mode: none`) |

> **Phiên bản image:** tag của các image bên thứ ba ở bảng trên là mặc định; pin phiên bản qua biến `*_IMAGE_TAG` trong `.env` — xem [Nhóm phiên bản image](#nhóm-phiên-bản-image).
>
> **Bảo mật cổng:** hạ tầng (ollama, qdrant, neo4j) không có xác thực cho client nên chỉ publish trên `127.0.0.1` (truy cập được từ chính máy chạy Docker). `rag-api` và `agent-api` yêu cầu **Bearer token** (`RAG_API_TOKEN` / `AGENT_API_TOKEN` trong `.env.secrets`) cho mọi route trừ `GET /health` (agent-api miễn thêm trang `/ui`) — xem [Xác thực API bằng token](#xác-thực-api-bằng-token). Riêng `agent-api` và Open WebUI bind theo `BIND_ADDR` (mặc định `127.0.0.1`) — xem [Truy cập từ máy khác (LAN)](#truy-cập-từ-máy-khác-lan). Các container gọi nhau qua network nội bộ `yan` (`http://rag-api:8090`, `http://ollama:11434`…), không qua cổng host.

### Phân nhóm model theo chức năng

| Nhóm | Env vars | Vai trò |
|---|---|---|
| Embedding | `EMBEDDING_MODEL` | Chuyển đổi văn bản → vector cho Qdrant |
| Chat RAG | `CHAT_MODEL` | Sinh câu trả lời từ context RAG trong rag-api |
| Planner | `CODING_PLANNER_MODEL` | Lập kế hoạch danh sách file trước khi sinh code |
| Reasoning (phân tích) | `BA_MODEL` `PM_MODEL` `SA_MODEL` `TA_MODEL` `DA_MODEL` | Các agent phân tích nghiệp vụ và kiến trúc |
| Team Lead | `TL_MODEL` | Lập kế hoạch task kỹ thuật cho các engineer |
| Coding (sinh code) | `FE_MODEL` `MOBILE_MODEL` `BE_MODEL` `DBA_MODEL` `TECH_LEAD_MODEL` `DEVSECOPS_MODEL` | Các agent sinh code, schema, manifest |
| Creative / QA | `DESIGNER_MODEL` `TESTER_MODEL` | Thiết kế UI/UX và viết test |
| Clarifier | `CLARIFIER_MODEL` | Kiểm tra toàn bộ output — phát hiện gap, mâu thuẫn, assumption |

> **Lưu ý:** Đổi `EMBEDDING_MODEL` yêu cầu re-ingest toàn bộ tài liệu (`POST /ingest {"reset": true}`). Mọi model khác chỉ cần `docker compose restart agent-api` hoặc `rag-api`.

---

## 2. Kiến trúc hệ thống

```
Người dùng
    │
    ├── Open WebUI (8085) ──────────────────────────────────────────────┐
    │       │                                                           │
    │       ├── yan_knowledge_base.py ──► RAG API (8090)                │
    │       │                               ├── Qdrant (6333)           │
    │       │                               │     └── vector search     │
    │       │                               ├── Neo4j (7687)            │
    │       │                               │     └── graph enrichment  │
    │       │                               └── Ollama (11434)          │
    │       │                                     ├── embed model       │
    │       │                                     └── chat model        │
    │       │                                                           │
    │       └── yan_agent_workflow.py ──► Agent API (8091) ─────────────┘
    │                                        └── LangGraph SDLC Workflow
    │                                              ├── 15 agent nodes
    │                                              ├── Ollama (per-role models)
    │                                              └── RAG API (rag_query_hint)
    │
    └── Trực tiếp qua curl / HTTP client
            ├── Agent API  (8091)
            └── RAG API    (8090)
```

### Kiến trúc Hybrid RAG (rag-api)

```
POST /ask ───┬───► Qdrant  dense  (cosine)  ─┐
             │                               ├─ RRF fusion ─► ngưỡng ─► rerank (tùy chọn) ─► top-k
             ├───► Qdrant  sparse (từ khóa) ─┘
             │
             └───► Neo4j   graph search     (entity co-occurrence, lọc cùng project/module)
                     │
                     └──── gộp ──► Ollama (chat model) ──► trả lời có trích dẫn [n]
```

Mỗi request `/ask` (và `/retrieve`, trừ bước sinh câu trả lời):
1. Embed câu hỏi bằng embedding model, kèm instruction kiểu Qwen3 (`EMBED_QUERY_INSTRUCTION`; tài liệu embed nguyên văn)
2. **Hybrid search** trong Qdrant: nhánh dense (cosine) + nhánh sparse (vector thưa từ khóa, IDF do Qdrant tính, tokenizer offline — khớp tên hàm, mã lỗi, `tenant_id`, tiếng Việt gõ không dấu…), mỗi nhánh lấy `RAG_CANDIDATE_POOL` ứng viên rồi gộp bằng **RRF**
3. Loại ứng viên có cosine dense dưới `RAG_SCORE_THRESHOLD` (0 = tắt); nếu đặt `RERANKER_URL` thì rerank bằng cross-encoder cục bộ (lỗi reranker → giữ thứ tự RRF) và lọc theo `RERANK_SCORE_THRESHOLD`; cắt còn top-k
4. Neo4j tìm thêm chunks liên quan qua entity co-occurrence, **chỉ trong cùng project/module** (nếu `GRAPH_ENABLED=true`)
5. Đưa context (mỗi nguồn là khối `[n]`) vào LLM; câu trả lời trích dẫn `[n]`, số `[n]` không tồn tại bị loại (`citations` / `invalid_citations` trong response)

> **Chunking theo cấu trúc:** Markdown tách theo heading trước (breadcrumb `file › H1 › H2` được embed kèm chunk và lưu ở `section`), code dùng splitter theo ngôn ngữ (`.py .js .jsx .ts .tsx .java .go .rs .cs`), PDF gộp các trang rồi mới cắt (giữ `page_start`/`page_end`). Kích thước đo bằng `CHUNK_LENGTH_UNIT` (`chars` | `tokens`).
>
> **Nâng cấp từ bản cũ:** collection tạo trước khi có hybrid search vẫn truy vấn được nhưng **chỉ dense** (log cảnh báo). Chạy `POST /reset-ingest` **một lần cho mỗi project** để có hybrid search + chunking mới — xem [Nâng cấp lên bản có xác thực token](#nâng-cấp-lên-bản-có-xác-thực-token). Đo chất lượng truy hồi (recall@k, MRR) trước/sau khi đổi cấu hình bằng [`eval/`](eval/README.md).

### Module-scoped RAG

Khi tổ chức tài liệu theo thư mục con, mỗi chunk được gán `module` tự động:

```
data/raw/{project}/{module}/file.md  →  module = tên thư mục con
data/raw/{project}/file.md           →  module = project (flat file)
```

Ví dụ:
```
data/raw/yanlib/auth/auth-prd.md        →  project=yanlib, module=auth
data/raw/yanlib/billing/schema.md       →  project=yanlib, module=billing
data/raw/yanlib/spec.md                 →  project=yanlib, module=yanlib
```

Dùng filter `module` trong `/ask` để giới hạn search phạm vi nhỏ hơn, tăng độ chính xác:

```bash
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "JWT refresh token flow?", "project": "yanlib", "module": "auth"}' | jq
```

---

## 3. SDLC Workflow — 15 bước

Agent API điều phối một pipeline 15 AI agents chạy tuần tự theo mô hình LangGraph StateGraph. Mỗi agent nhận output rút gọn của các agent phụ thuộc làm context, đồng thời có thể truy vấn RAG knowledge base với `rag_query_hint` riêng để tăng độ chính xác.

```
BA → PM → SA → TA → Designer → Team Lead → FE → Mobile → DBA → BE → DA → Tech Lead → Tester → DevSecOps → Clarifier
```

| Bước | Role | Tên đầy đủ | Model | Phụ thuộc | Đầu ra chính |
|---|---|---|---|---|---|
| 1 | `ba` | Business Analysis | `BA_MODEL` | — | BRD, user stories, RTM, WBS |
| 2 | `pm` | Project Management | `PM_MODEL` | ba | Sprint plan, RAID log, milestone, roadmap |
| 3 | `sa` | Solution Architecture | `SA_MODEL` | ba, pm | C4 diagrams, API contracts, ADRs |
| 4 | `ta` | Technical Architecture | `TA_MODEL` | ba, sa | Tech stack, TDR, trade-off analysis |
| 5 | `designer` | UI/UX Design | `DESIGNER_MODEL` | ba, sa, ta | Wireframes, design system, component spec |
| 6 | `tl` | Team Lead / Task Planning | `TL_MODEL` | ba, sa, ta, designer | Task boards FE/Mobile/BE/DBA theo sprint |
| 7 | `fe` | Frontend Engineering | `FE_MODEL` | ba, sa, ta, designer, tl | React/Vue/Angular code + checklist |
| 8 | `mobile` | Mobile Engineering | `MOBILE_MODEL` | ba, sa, ta, designer, tl | Flutter/React Native code + checklist |
| 9 | `dba` | Database Architecture | `DBA_MODEL` | ba, sa, ta, tl | SQL schema / Mongoose models, indexes + checklist |
| 10 | `be` | Backend Implementation | `BE_MODEL` | ba, sa, ta, fe, mobile, dba, tl | NestJS/FastAPI/Express code + checklist |
| 11 | `da` | Data Analysis & Reporting | `DA_MODEL` | ba, sa, dba | KPI, dashboard spec, SQL/aggregation queries |
| 12 | `tech_lead` | Code Review & Standards | `TECH_LEAD_MODEL` | sa, fe, mobile, be, dba | ARCHITECTURE.md, security review, refactor plan |
| 13 | `tester` | Testing & QA | `TESTER_MODEL` | be, fe, mobile, tech_lead, designer | Test cases, UAT checklist, edge case matrix |
| 14 | `devsecops` | Infrastructure & CI/CD | `DEVSECOPS_MODEL` | sa, ta, tech_lead, tester | Dockerfile, K8s manifests, CI/CD pipeline YAML |
| 15 | `clarifier` | Cross-Role Gap Review | `CLARIFIER_MODEL` | tất cả 14 agent trước | Audit report, contradiction log, regen list |

### Cơ chế sinh code (Artifact Roles)

Các agent `fe`, `mobile`, `be`, `dba`, `tech_lead`, `devsecops` (role `mode="codegen"` — xem [Role registry](#role-registry--cấu-hình-hành-vi-theo-role)) sử dụng quy trình sinh code **2 pha**. `da` là role báo cáo (gọi LLM một lần) nhưng code block trong output vẫn được trích thành artifact.

**Pha 1 — Lập kế hoạch file:**
- `CODING_PLANNER_MODEL` (model nhẹ, ví dụ `granite4.1:8b`) nhận **toàn bộ** TL task board của role. Board dài hơn ngân sách ~3.000 ký tự thì chỉ cắt bớt chữ của các task dài nhất — không task nào bị bỏ
- Context gửi planner tính theo **token ước lượng** (không tải tokenizer): đề bài rút gọn còn `PLANNER_INPUT_TOKENS` (mặc định 600) + tech stack ở đầu, toàn khối context tối đa `PLANNER_CONTEXT_TOKENS` (mặc định 3500)
- Sinh JSON array các file cần tạo: `[{"filename": "src/auth/login.tsx", "description": "...", "language": "typescript"}]`
- Tối đa `MAX_FILES_PER_ROLE` file mỗi role

**Pha 2 — Sinh từng file:**
- Mỗi file được sinh độc lập bằng coding model với **khối context riêng của file** (ngân sách `FILEGEN_CONTEXT_TOKENS`, mặc định 3000): đề bài rút gọn, TL task mà file cover, đoạn SA (API contract) và DBA (schema) liên quan tới file, đoạn liên quan từ output upstream khác, và `FILEGEN_RAG_TOP_K` (mặc định 2) chunk RAG truy vấn riêng cho file — model không còn phải bịa endpoint/field
- Nếu còn task TL chưa được cover → **pha follow-up**: lên kế hoạch thêm file và sinh tiếp. Pass follow-up có thể thử lại file lỗi một lần
- Giữa các file và trước mỗi lời gọi LLM, agent-api kiểm tra yêu cầu hủy và ngân sách `WORKFLOW_MAX_SECONDS` — hết giờ thì dừng với output một phần
- Cuối output: khối `## Output Summary`, section lỗi sinh file, section `## ⚠️ Static checks` (kiểm tra tĩnh **offline** trên file sinh ra: JSON/YAML/Python parse được, `curl … | sh`, image `:latest`/không tag, `privileged`, secret viết cứng…) và Task Completion Checklist. Kết quả static check còn được lưu ở `static_checks` của workflow record

**Giới hạn và chịu lỗi của mỗi lời gọi LLM:** timeout httpx thật (`OLLAMA_REQUEST_TIMEOUT`) và trần token `num_predict` theo loại lời gọi (`PLANNER_NUM_PREDICT` / `FILEGEN_NUM_PREDICT` / `REPORT_NUM_PREDICT`, nhân ×2 khi model suy luận) — xem [Nhóm Agent API](#nhóm-agent-api). Thinking khi sinh file bật/tắt bằng `FILEGEN_THINK`. Khi chạm trần, agent-api ghi log cảnh báo `chạm trần ...`. Lỗi **hạ tầng** (mất kết nối, timeout, HTTP 5xx) được thử lại tối đa `LLM_MAX_RETRIES` lần (backoff mũ `LLM_RETRY_BASE_SECONDS`·2ⁿ + jitter); sau `LLM_CIRCUIT_BREAKER_THRESHOLD` lời gọi liên tiếp vẫn lỗi hạ tầng, **circuit breaker** mở và workflow dừng với `status = "failed"` (lỗi `Workflow dừng: Ollama lỗi hạ tầng liên tiếp (circuit breaker mở): …`) thay vì chạy tiếp các bước trên output lỗi.

**File sinh lỗi:** file lỗi (timeout, lỗi Ollama, model trả nội dung rỗng hoặc chạm trần giữa lúc suy luận) **không** được lưu thành artifact. Output của role có thêm section `## ⚠️ File generation errors` liệt kê từng file lỗi kèm lỗi ngắn gọn, và các task TL tương ứng hiện ⏳ trong checklist. Nếu **không file nào** sinh được, bước bị đánh dấu lỗi: output bắt đầu bằng `[LỖI trong {role}]` và role nằm trong `failed_steps` của workflow.

**Task Completion Checklist:**
Cuối output của mỗi engineer agent luôn có bảng checklist đối chiếu từng task TL với file đã sinh:

| # | Task | Priority | Status | File(s) / Section |
|---|------|----------|--------|-------------------|
| 1 | Setup project scaffolding | P0 | ✅ Done | `src/main.tsx`, `vite.config.ts` |
| 2 | Implement login form | P0 | ⏳ Partial | `src/pages/Login.tsx` |
| 3 | API integration layer | P1 | ❌ Missing | — |

`✅ Done` chỉ khi file khớp task đã sinh thành công **và** nội dung file có bằng chứng từ khóa của task; `⏳ Partial` khi file khớp task đã sinh nhưng nội dung thiếu bằng chứng; `❌ Missing` khi không file nào sinh thành công khớp task.

### Clarifier Regen Loop

Sau khi workflow hoàn tất, Clarifier phân tích §10 "Recommended Re-generation List" của chính nó. Nếu có agent nào cần re-generate:
1. Re-run từng agent được chỉ định **cùng mọi role phụ thuộc bắc cầu** của nó (theo `depends_on`, chỉ role được phép re-gen), theo thứ tự WORKFLOW_STEPS, với output đã cập nhật. Role phụ thuộc không được phép re-gen (vd. `tester`) được đánh dấu `stale_steps` — output dựa trên input cũ
2. Re-run Clarifier lại để đánh giá kết quả
3. Lặp tối đa `CLARIFIER_REGEN_LOOPS` lần (mặc định = 1)

Tắt tính năng: `CLARIFIER_REGEN_LOOPS=0` trong `.env`.

### Role registry — cấu hình hành vi theo role

`AgentConfig` trong `agent-api/agents.py` là **nguồn sự thật duy nhất** cho hành vi của từng role. Các bảng trong `workflow.py`/`artifacts.py` (role có artifact, role được re-gen, section TL board, giới hạn context…) được dẫn xuất tự động từ `AGENTS` lúc khởi động — không sửa bảng trực tiếp.

| Field | Ý nghĩa | Role hiện tại |
|---|---|---|
| `mode` | `"codegen"`: sinh code 2 pha (planner lập danh sách file → sinh từng file); `"report"` (mặc định): gọi LLM một lần | codegen: fe, mobile, be, dba, tech_lead, devsecops |
| `extract_artifacts` | Trích code block trong output ra file (tab Artifacts, tải ZIP) | fe, mobile, be, dba, da, tech_lead, devsecops |
| `regen_eligible` | Được chạy lại trong [Clarifier Regen Loop](#11-clarifier-regen-loop) (§10 của Clarifier) | fe, mobile, be, dba, da, tech_lead, devsecops |
| `tl_sections` | Từ khóa heading TL task board dành cho role | fe, mobile, be, dba |
| `per_dep_chars` | Số ký tự tối đa lấy từ output mỗi agent phụ thuộc (mặc định 3.000) | tech_lead 800, devsecops 1.000, tester 3.000, clarifier 1.500 |
| `wants_date_hint` | Chèn ngày hiện tại vào context (timeline/sprint không dùng ngày quá khứ) | ba, pm, sa, ta |
| `wants_db_hint` | Chèn gợi ý kiểu DB (SQL/NoSQL/cả hai) suy từ tech stack. Tech stack có cả SQL lẫn NoSQL (vd. PostgreSQL + MongoDB) → cả DBA và DA nhận gợi ý cho DB hỗn hợp | dba, da |
| `review_context` | Mỗi lần sinh file kèm context rút gọn của các agent trước | tech_lead, devsecops |

**Thêm role mới:**
1. Khai báo `MODEL_XXX = os.environ.get("XXX_MODEL", "<default>")`, thêm `XXX_MODEL` vào `.env` và khối `environment:` của agent-api trong `docker-compose.yml`.
2. Thêm `AgentConfig` vào `AGENTS` (step_id, role, name, model, depends_on, rag_query_hint, system_prompt) và đặt các field hành vi ở bảng trên — mặc định là role `"report"` không có hành vi đặc biệt.
3. Chèn role vào `WORKFLOW_STEPS` (và danh sách step trong `open-webui-tools/yan_agent_workflow.py`, mảng `STEPS` của giao diện `agent-api/static/workflow.html` — `label` là phần trước " Agent" trong `name` — cùng các số "15 bước" hiển thị trong trang).
4. Nếu `regen_eligible=True`: thêm alias tên role vào `_REGEN_ROLE_RE` trong `workflow.py`. Nếu `wants_db_hint=True`: thêm câu chữ gợi ý DB cho role trong `_build_context_parts`.
5. Chạy `python -m pytest tests/test_role_registry*.py tests/test_workflow_ui.py` — test kiểm tra bảng dẫn xuất và các bất biến (codegen ⇒ trích artifact, TL board/review chỉ cho codegen, planning roles không re-gen...) và việc `STEPS` của UI khớp `WORKFLOW_STEPS`/`AGENTS` (thứ tự, label, tên rút gọn, số bước).

---

## 4. Yêu cầu hệ thống

| Thành phần | Yêu cầu tối thiểu | Ghi chú |
|---|---|---|
| Docker Engine | ≥ 24.x | Docker Desktop (Windows/Mac) hoặc Docker Engine + Compose v2 (Linux) |
| RAM | ≥ 16 GB | Model 7B cần ~8 GB; model 35B cần ~24 GB với quantization |
| Dung lượng ổ cứng | ≥ 50 GB | Model + Docker images + data |
| GPU (tùy chọn) | NVIDIA với CUDA | Cải thiện tốc độ inference đáng kể; driver + NVIDIA Container Toolkit |
| CPU | ≥ 8 cores | Dùng khi không có GPU hoặc chạy song song nhiều model nhỏ |

**Định cỡ model theo tài nguyên:**

| RAM / VRAM | Khuyến nghị |
|---|---|
| 16 GB | Model 7B–8B (quantized Q4) cho tất cả roles |
| 32 GB | Model 14B–24B cho reasoning; model 7B cho coding |
| 64 GB+ | Model 35B+ cho reasoning; model 14B–32B cho coding |

---

## 5. Cấu trúc thư mục

```
rag-agent-platform/
├── .env                              # Nguồn cấu hình duy nhất (single source of truth) — KHÔNG chứa secret
├── .env.secrets                      # Secret thật (mật khẩu Neo4j, token watchtower, RAG_API_TOKEN, AGENT_API_TOKEN) — gitignored, tạo bằng scripts/init-secrets.sh
├── .env.secrets.example              # Mẫu .env.secrets: tên key + chú thích, giá trị rỗng
├── docker-compose.yml                # Định nghĩa toàn bộ dịch vụ của rag-agent-platform
├── setup.sh                          # Cài NVIDIA driver + container toolkit (sudo)
│
├── scripts/
│   ├── init-secrets.sh               → Tạo .env.secrets (giá trị ngẫu nhiên, quyền 600, không ghi đè; file cũ thiếu token API → nối thêm)
│   └── rotate-neo4j-password.sh      → Đổi mật khẩu Neo4j trên volume neo4j_data đã có
│
├── data/
│   ├── raw/                          # Tài liệu nguồn cho RAG
│   │   ├── {project}/                → Qdrant collection: yan_raw_docs__{project}
│   │   │   ├── {module}/             → chunk.module = {module}
│   │   │   │   └── *.md / *.pdf ...  → tài liệu được ingest
│   │   │   └── *.md                  → chunk.module = {project} (flat)
│   │   └── ...
│   ├── memory/                       # Phải ghi được bởi uid 10001 (container non-root) — xem Bước 2
│   │   ├── workflows.sqlite3         → Trạng thái mọi workflow (WORKFLOW_DB_PATH, SQLite WAL)
│   │   └── episodic/
│   │       └── workflow_runs.jsonl   → Log tự động mỗi workflow run (JSONL, xoay vòng .1 .2 …)
│   └── artifacts/                    # Phải ghi được bởi uid 10001
│       └── {workflow_id}/
│           └── {role}/
│               ├── _output.md        → Toàn bộ markdown output của agent
│               ├── src/Login.tsx     → File code được trích xuất
│               └── ...
│
├── rag-api/
│   ├── app.py                        → FastAPI endpoints: /ingest /reset-ingest /ingest/jobs /ask /retrieve /projects /graph/* /health /metrics + Bearer auth, TrustedHost, request id
│   ├── ingest.py                     → Pipeline: load → split (heading/ngôn ngữ/PDF) → embed dense + sparse → upsert Qdrant (alias blue/green) + Neo4j
│   ├── rag_sparse.py                 → Vector thưa (từ khóa) offline cho hybrid search
│   ├── rag_rerank.py                 → Client reranker tùy chọn (TEI / API kiểu Jina)
│   ├── rag_metrics.py                → Metric Prometheus của rag-api
│   ├── graph.py                      → Neo4j GraphRAG: entity extraction & co-occurrence
│   ├── requirements.txt              → Khai báo dependency (cận trên/dưới)
│   ├── requirements.lock             → Bản ghim đầy đủ kèm sha256 — Dockerfile cài bằng --require-hashes
│   ├── .dockerignore
│   └── Dockerfile                    → python:3.11-slim, chạy bằng uid 10001 (non-root)
│
├── agent-api/
│   ├── app.py                        → FastAPI SDLC orchestrator: /workflow/run /status /cancel /agent/{role} /artifacts /health/ready /metrics, hàng đợi, resume
│   ├── agents.py                     → 15 AgentConfig: model, system_prompt, depends_on, rag_query_hint + hành vi per-role (role registry)
│   ├── workflow.py                   → LangGraph StateGraph: node factory, context builder, artifact generator (điều phối)
│   ├── prompts.py                    → Prompt template + hằng chuỗi dùng chung
│   ├── parsers.py                    → Parse output LLM: TL task board, Clarifier §10, JSON planner, <think>
│   ├── codegen_context.py            → Context theo ngân sách token cho từng file / planner / output phụ thuộc
│   ├── token_budget.py               → Ước lượng token dùng chung (không tải tokenizer)
│   ├── task_tracking.py              → Đối chiếu TL task ↔ file sinh ra (Task Completion Checklist)
│   ├── static_checks.py              → Kiểm tra tĩnh offline cho file sinh ra (section ⚠️ Static checks)
│   ├── resilience.py                 → Retry/backoff, circuit breaker, hủy/hạn chót, metric bước
│   ├── regen.py                      → Clarifier Regen Loop (re-run cả role phụ thuộc, stale_steps)
│   ├── rag_client.py                 → Truy vấn RAG theo role + POST /retrieve (Bearer, RAG_RETRIEVE_TIMEOUT)
│   ├── agent_security.py             → Bearer auth, TrustedHost, giới hạn body (MAX_REQUEST_BYTES)
│   ├── agent_metrics.py              → Metric Prometheus của agent-api
│   ├── artifacts.py                  → Trích xuất file code từ markdown output, lưu vào disk
│   ├── llm.py                        → Factory ChatOllama: timeout httpx thật, trần num_predict, FILEGEN_THINK
│   ├── store.py                      → Lưu trạng thái workflow vào SQLite + khôi phục lúc khởi động
│   ├── requirements.txt              → Khai báo dependency (cận trên/dưới)
│   ├── requirements.lock             → Bản ghim đầy đủ kèm sha256 — Dockerfile cài bằng --require-hashes
│   ├── .dockerignore
│   ├── Dockerfile                    → python:3.12-slim, chạy bằng uid 10001 (non-root)
│   └── static/                       → Phục vụ tại /ui (workflow.html) và /ui/static/<path>
│       ├── workflow.html             → SDLC Workflow UI (single-page app)
│       └── vendor/                   → marked, DOMPurify, highlight.js, JSZip (+ LICENSE) — UI chạy offline
│
├── open-webui-tools/
│   ├── yan_knowledge_base.py         → Open WebUI tool: query RAG knowledge base
│   └── yan_agent_workflow.py         → Open WebUI tool: chạy / theo dõi / hủy SDLC workflow hoặc agent đơn lẻ
│
├── eval/                             → Đo chất lượng truy hồi (recall@k, MRR) trên golden set — xem eval/README.md
├── tests/                            → pytest (chạy không cần Docker) — xem mục 19
├── pyproject.toml                    → Cấu hình pytest, ruff, mypy
└── .github/workflows/ci.yml          → CI: ruff + mypy + pytest (Python 3.11 / 3.12)
```

**Định dạng file được hỗ trợ khi ingest:**
`.md` `.txt` `.pdf` `.docx` `.csv` `.json` `.jsonl` `.yaml` `.yml` `.xml` `.html` `.py` `.js` `.ts` `.go` `.rs` `.java` `.cs` `.sh` `.sql` `.log`

---

## 6. Thiết lập từ đầu — hướng dẫn từng bước

### Bước 1 — Chuẩn bị file `.env`

Điền các biến bắt buộc vào `.env` (file này **được commit vào git** nên chỉ chứa cấu hình không bí mật — mật khẩu/token nằm trong `.env.secrets`, xem [Bước 1b](#bước-1b--tạo-secrets-envsecrets)):

```env
# ─── Truy cập mạng ───────────────────────────────────────────────────────────
TZ=Asia/Ho_Chi_Minh
# 0.0.0.0 = mở agent-api UI + Open WebUI cho LAN (khi đó cần WEBUI_AUTH=true và
# AGENT_API_TOKEN trong .env.secrets — thiếu token thì agent-api từ chối khởi động)
BIND_ADDR=127.0.0.1
# Host header được chấp nhận (chống DNS rebinding). BIND_ADDR=0.0.0.0 thì thêm IP/tên máy LAN:
# AGENT_ALLOWED_HOSTS=localhost,127.0.0.1,agent-api,192.168.1.20
# RAG_ALLOWED_HOSTS=localhost,127.0.0.1,rag-api

# ─── Ollama ──────────────────────────────────────────────────────────────────
OLLAMA_HOST=0.0.0.0
OLLAMA_ORIGINS=*
OLLAMA_CONTEXT_LENGTH=32768
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_NUM_PARALLEL=1
OLLAMA_KEEP_ALIVE=5m
OLLAMA_REQUEST_TIMEOUT=1200

# ─── Models ──────────────────────────────────────────────────────────────────
EMBEDDING_MODEL=qwen3-embedding:8b
CHAT_MODEL=qwen3.6:35b
CODING_PLANNER_MODEL=granite4.1:8b

BA_MODEL=qwen3.6:35b
PM_MODEL=qwen3.6:35b
SA_MODEL=qwen3.6:35b
TA_MODEL=qwen3.6:35b
DA_MODEL=qwen3.6:35b

TL_MODEL=north-mini-code-1.0:q4_K_M

FE_MODEL=north-mini-code-1.0:q4_K_M
MOBILE_MODEL=north-mini-code-1.0:q4_K_M
BE_MODEL=north-mini-code-1.0:q4_K_M
DBA_MODEL=north-mini-code-1.0:q4_K_M
TECH_LEAD_MODEL=north-mini-code-1.0:q4_K_M
DEVSECOPS_MODEL=north-mini-code-1.0:q4_K_M

DESIGNER_MODEL=gemma4:31b
TESTER_MODEL=qwen3.6:35b
CLARIFIER_MODEL=qwen3.6:35b

# ─── RAG ─────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL=http://ollama:11434
RAG_API_URL=http://rag-api:8090
RAG_TOP_K=5
RAG_TIMEOUT=600
RAG_LOG_LEVEL=INFO
RAW_DATA_DIR=/data/raw
COLLECTION_NAME=yan_raw_docs
QDRANT_URL=http://qdrant:6333
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
UPSERT_BATCH_SIZE=64
INGEST_EMBED_WORKERS=2
# INGEST_EMBED_RETRIES=3
# CHUNK_LENGTH_UNIT=chars
# EMBED_QUERY_INSTRUCTION=
# RAG_CANDIDATE_POOL=30
# RAG_SCORE_THRESHOLD=0
# RERANKER_URL=
# RERANKER_API=tei
# RERANKER_MODEL=
# RERANKER_TIMEOUT=15
# RERANK_SCORE_THRESHOLD=

# ─── Neo4j ───────────────────────────────────────────────────────────────────
NEO4J_URI=bolt://neo4j:7687
NEO4J_USERNAME=neo4j
# NEO4J_PASSWORD → .env.secrets (Bước 1b), KHÔNG đặt ở đây
NEO4J_DATABASE=neo4j
GRAPH_ENABLED=true
GRAPH_ENTITY_EXTRACTION=false

# ─── Open WebUI ──────────────────────────────────────────────────────────────
OPEN_WEBUI_PORT=8085
WEBUI_AUTH=false
WEBUI_NAME=rag-agent-platform
VECTOR_DB=qdrant
QDRANT_PREFER_GRPC=false
ENABLE_QDRANT_MULTITENANCY_MODE=false
QDRANT_COLLECTION_PREFIX=yan_raw_docs
RAG_EMBEDDING_ENGINE=ollama

# ─── Watchtower ──────────────────────────────────────────────────────────────
# WATCHTOWER_HTTP_API_TOKEN → .env.secrets (Bước 1b), KHÔNG đặt ở đây
# 6 trường (giây phút giờ ngày tháng thứ), tính theo TZ ở trên → 04:00 hằng ngày
WATCHTOWER_SCHEDULE=0 0 4 * * *

# ─── Agent API (tùy chọn — đã có mặc định trong docker-compose.yml) ──────────
MAX_FILES_PER_ROLE=6
CLARIFIER_REGEN_LOOPS=1
# WORKFLOW_MAX_SECONDS=7200
# WORKFLOW_CONCURRENCY=1
# WORKFLOW_MAX_QUEUE=20
# WORKFLOW_DB_PATH=/data/memory/workflows.sqlite3
# WORKFLOW_RESUME_ON_RESTART=true
# WORKFLOW_MAX_RESUME_ATTEMPTS=2
# WORKFLOW_RUNS_LOG_MAX_BYTES=5242880
# WORKFLOW_RUNS_LOG_BACKUPS=3
# MAX_REQUEST_BYTES=1048576
# RAG_RETRIEVE_TIMEOUT=30
# LLM_MAX_RETRIES=3
# LLM_RETRY_BASE_SECONDS=2
# LLM_CIRCUIT_BREAKER_THRESHOLD=3
# FILEGEN_CONTEXT_TOKENS=3000
# FILEGEN_RAG_TOP_K=2
# PLANNER_CONTEXT_TOKENS=3500
# PLANNER_INPUT_TOKENS=600
# PLANNER_NUM_PREDICT=2048
# FILEGEN_NUM_PREDICT=8192
# REPORT_NUM_PREDICT=16384
# FILEGEN_THINK=
```

> Token API (`RAG_API_TOKEN`, `AGENT_API_TOKEN`) là secret → nằm trong `.env.secrets` (Bước 1b), **không** đặt trong `.env`.

### Bước 1b — Tạo secrets (`.env.secrets`)

Mật khẩu Neo4j, token HTTP API của watchtower và token Bearer của hai API (`RAG_API_TOKEN`, `AGENT_API_TOKEN`) **không** nằm trong `.env` (file được commit) mà trong `.env.secrets` — file bị `.gitignore` chặn, quyền `600`, được `docker-compose.yml` nạp qua `env_file:` cho đúng bốn service cần nó (`neo4j`, `rag-api`, `agent-api`, `watchtower`; mỗi service chỉ thấy secret của mình). Cài mới chỉ cần chạy **một lần, trước lần `docker compose up` đầu tiên**, bằng **user thường** (không `sudo` — file phải thuộc user chạy `docker compose`):

```bash
scripts/init-secrets.sh
```

Script sinh giá trị ngẫu nhiên mạnh (64 ký tự hex, `openssl rand` hoặc `/dev/urandom`) cho `NEO4J_PASSWORD`, `NEO4J_AUTH` (= `neo4j/<NEO4J_PASSWORD>`, mật khẩu khởi tạo của container neo4j), `WATCHTOWER_HTTP_API_TOKEN`, `RAG_API_TOKEN` và `AGENT_API_TOKEN`; **không bao giờ ghi đè** `.env.secrets` đã có (chạy lại an toàn; file đã có mà thiếu/rỗng key — vd. copy nguyên `.env.secrets.example` — thì báo tên key lỗi và thoát 1, không sửa file) và không in giá trị ra màn hình. Ngoại lệ duy nhất: file cũ hợp lệ nhưng **chưa có dòng** `RAG_API_TOKEN` / `AGENT_API_TOKEN` (tạo trước khi có xác thực API) → script **nối thêm** đúng các dòng còn thiếu (token mới) vào cuối file, giữ nguyên mọi giá trị đã có. Danh sách key + chú thích: `.env.secrets.example`. Cần `bash` (Windows: chạy trong WSL hoặc Git Bash).

> - Thiếu `.env.secrets` thì `docker compose up` / `config` dừng ngay với lỗi `env file .../.env.secrets not found` — chạy `scripts/init-secrets.sh`.
> - `NEO4J_AUTH` chỉ có tác dụng ở lần start **đầu tiên** của volume `neo4j_data` rỗng. Đổi mật khẩu Neo4j về sau (volume đã có dữ liệu): sửa `NEO4J_PASSWORD` **và** `NEO4J_AUTH` trong `.env.secrets` (hoặc đổi tên file cũ rồi chạy lại `scripts/init-secrets.sh`), chạy `scripts/rotate-neo4j-password.sh` (hỏi mật khẩu cũ), rồi `docker compose up -d`.
> - Xem/dùng token watchtower mà không in ra màn hình: `set -a; . ./.env.secrets; set +a` rồi dùng `$WATCHTOWER_HTTP_API_TOKEN` (xem [Watchtower — Auto-update](#watchtower--auto-update)). Cũng cách đó cho `$RAG_API_TOKEN` / `$AGENT_API_TOKEN` trong các lệnh `curl` của README — xem [Xác thực API bằng token](#xác-thực-api-bằng-token).
> - Bản cài **trước** khi có `.env.secrets` (secret từng nằm trong `.env` và trong lịch sử git): làm theo [Nâng cấp bản cài cũ — chuyển secret sang .env.secrets](#nâng-cấp-bản-cài-cũ--chuyển-secret-sang-envsecrets).

### Xác thực API bằng token

| Service | Header bắt buộc | Route không cần token |
|---|---|---|
| `rag-api` (8090) | `Authorization: Bearer $RAG_API_TOKEN` | `GET /health` |
| `agent-api` (8091) | `Authorization: Bearer $AGENT_API_TOKEN` | `GET /health`, trang `GET /ui` (`/ui/`) và file tĩnh `/ui/static/*` |

- Thiếu/sai token → `401` (header `WWW-Authenticate: Bearer`). `rag-api` với `RAG_API_TOKEN` rỗng thì **tắt** xác thực (chỉ log cảnh báo). `agent-api` với `AGENT_API_TOKEN` rỗng chỉ chạy được khi `BIND_ADDR` là loopback (`127.0.0.1`/`localhost`/`::1`) — `BIND_ADDR=0.0.0.0` mà không có token thì agent-api **từ chối khởi động**.
- agent-api tự gửi `RAG_API_TOKEN` khi gọi `rag-api` `/retrieve` (cả hai cùng đọc `.env.secrets`).
- **Host header** phải thuộc `ALLOWED_HOSTS` của service (compose lấy từ `AGENT_ALLOWED_HOSTS` / `RAG_ALLOWED_HOSTS` trong `.env`, mặc định `localhost,127.0.0.1,agent-api` / `localhost,127.0.0.1,rag-api`), sai → `400`. Khi `BIND_ADDR=0.0.0.0` và mở UI bằng IP/tên máy trong LAN, thêm IP/tên đó vào `AGENT_ALLOWED_HOSTS`.

Nạp token vào shell hiện tại (không in ra màn hình) trước khi chạy các lệnh `curl` trong README — mọi ví dụ bên dưới dùng `$RAG_API_TOKEN` / `$AGENT_API_TOKEN`:

```bash
set -a; . ./.env.secrets; set +a
```

Cần chính giá trị token để dán vào UI / Valve của Open WebUI (in ra màn hình — đừng dán vào chat/issue):

```bash
sed -n 's/^AGENT_API_TOKEN=//p' .env.secrets
sed -n 's/^RAG_API_TOKEN=//p' .env.secrets
```

- **UI `/ui`:** trang mở được không cần token; lần gọi API đầu tiên bị `401` thì UI hỏi token. Nút **🔑 Token** trên header để đổi/xóa. Token chỉ lưu trong `sessionStorage` của tab (mất khi đóng tab) và gửi qua header `Authorization`.
- **Open WebUI tools:** đặt Valve `rag_api_token` (tool `yan_knowledge_base`) và `agent_api_token` (tool `yan_agent_workflow`) — xem [mục 13](#13-open-webui--custom-tools).

### Bước 2 — Khởi động rag-agent-platform

`rag-api` và `agent-api` chạy bằng user **không phải root** (uid/gid `10001`). agent-api cần **ghi** vào hai thư mục bind-mount `./data/memory` và `./data/artifacts`, nên tạo sẵn và giao quyền cho uid 10001 (Linux; Docker Desktop trên Windows/Mac thường không cần):

```bash
mkdir -p data/raw data/memory data/artifacts && sudo chown -R 10001:10001 data/memory data/artifacts
```

> Bỏ qua bước này thì Docker tự tạo thư mục thuộc root → agent-api log lỗi `MEMORY_DIR=... không ghi được bởi uid=10001` và không mở được SQLite. rag-api chỉ **đọc** `./data/raw` — quyền mặc định (644/755) là đủ.

```bash
docker compose up -d
```

Lần đầu sẽ pull image (~2–5 GB). Theo dõi tiến trình:

```bash
docker compose logs -f
```

Chờ đến khi tất cả container ở trạng thái `healthy`:

```bash
docker compose ps
```

> `ollama`, `qdrant`, `neo4j`, `rag-api`, `agent-api` đều có healthcheck. Thứ tự khởi động: `rag-api` chờ `ollama` + `qdrant` **healthy**; `agent-api` chờ thêm `rag-api` healthy; Open WebUI chờ `ollama` + `qdrant` healthy. `neo4j` cố ý chỉ là `service_started` với `rag-api` (graph là tùy chọn, rag-api degrade graceful) — Neo4j (JVM) thường mất vài chục giây mới `healthy`, lâu hơn một chút ở lần start đầu (khởi tạo database trên volume rỗng). Neo4j chạy **không plugin** (không APOC): rag-api chỉ dùng Cypher thuần, nên container không phải tải jar từ internet khi tạo.

### Bước 3 — Pull models Ollama

Pull tất cả model đang khai báo trong `.env` (tự động loại trùng):

```bash
grep -E '^(EMBEDDING_MODEL|CHAT_MODEL|CODING_PLANNER_MODEL|BA_MODEL|PM_MODEL|SA_MODEL|TA_MODEL|DA_MODEL|TL_MODEL|FE_MODEL|MOBILE_MODEL|BE_MODEL|DBA_MODEL|TECH_LEAD_MODEL|DEVSECOPS_MODEL|TESTER_MODEL|DESIGNER_MODEL|CLARIFIER_MODEL)=' .env \
  | cut -d= -f2 \
  | sort -u \
  | xargs -I {} docker exec ollama ollama pull "{}"
```

Xác nhận:

```bash
docker exec ollama ollama list
```

### Bước 4 — Tổ chức tài liệu RAG

Đặt tài liệu vào thư mục con theo cấu trúc `data/raw/{project}/{module}/`:

```bash
mkdir -p data/raw/myproject/auth
mkdir -p data/raw/myproject/billing
mkdir -p data/raw/myproject/api

cp docs/auth-prd.md         data/raw/myproject/auth/
cp docs/billing-schema.md   data/raw/myproject/billing/
cp docs/api-contracts.md    data/raw/myproject/api/
cp docs/overview.md         data/raw/myproject/
```

Cấu trúc kết quả:

```
data/raw/myproject/
├── auth/
│   └── auth-prd.md          → module=auth
├── billing/
│   └── billing-schema.md    → module=billing
├── api/
│   └── api-contracts.md     → module=api
└── overview.md              → module=myproject (flat)
```

### Bước 5 — Ingest tài liệu

```bash
set -a; . ./.env.secrets; set +a      # nạp RAG_API_TOKEN / AGENT_API_TOKEN (một lần mỗi shell)

# Ingest tất cả project
curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" | jq

# Hoặc ingest từng project
curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject"}' | jq
```

Kết quả thành công (ingest tất cả project — rút gọn; field đầy đủ xem [POST /ingest](#post-ingest)):

```json
{
  "status": "ok",
  "projects_ingested": ["myproject"],
  "total_documents": 4,
  "total_chunks": 142,
  "total_upserted": 142,
  "total_skipped_unchanged": 0,
  "reset": false,
  "details": {
    "myproject": {
      "status": "ok",
      "chunks": 142,
      "upserted": 142,
      "skipped_unchanged": 0,
      "failed_batches": 0,
      "batch_error": null,
      "graph_chunks_saved": 142,
      "stale_removed": 0,
      "index_format": "hybrid"
    }
  }
}
```

Ingest là **tăng dần**: chạy lại khi tài liệu không đổi trả `upserted: 0`, `skipped_unchanged: 142` và không gọi Ollama lần nào.

### Bước 6 — Kiểm tra hệ thống

```bash
# Kiểm tra RAG API (không cần token; ?deep=true kiểm tra cả Qdrant/Ollama/Neo4j, 503 nếu chưa sẵn sàng)
curl -s http://localhost:8090/health | jq
curl -s "http://localhost:8090/health?deep=true" | jq

# Kiểm tra Agent API (/health không cần token; /health/ready kiểm tra Ollama + SQLite)
curl -s http://localhost:8091/health | jq
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/health/ready | jq

# Test RAG query
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Auth flow hoạt động như thế nào?", "project": "myproject"}' | jq .answer

# Xem danh sách agent và model đang dùng
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/agents | jq
```

### Bước 7 — Chạy SDLC Workflow đầu tiên

```bash
# Submit workflow
curl -s -X POST http://localhost:8091/workflow/run \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Xây dựng hệ thống đăng nhập và quản lý phiên cho SaaS platform",
    "project": "myproject",
    "rag_enabled": true,
    "rag_top_k": 5,
    "tech_stack": [
      "Backend: NestJS (Node.js, TypeScript)",
      "Frontend: React + TypeScript + TanStack Query",
      "Mobile: React Native",
      "Database: PostgreSQL",
      "Cache: Redis",
      "Infra: Docker, Kubernetes"
    ]
  }' | jq
```

```json
{
  "workflow_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "pending",
  "queue_position": null,
  "message": "Workflow đã được xếp hàng. Poll GET /workflow/a1b2c3d4-.../status để kiểm tra trạng thái."
}
```

```bash
# Poll trạng thái (workflow thường mất 15–60 phút tùy model) — endpoint nhẹ, không kèm step_outputs
watch -n 30 'curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890/status | jq .status'

# Hoặc mở giao diện theo dõi trên trình duyệt (UI hỏi AGENT_API_TOKEN ở lần đầu)
#   http://localhost:8091/ui?id=a1b2c3d4-e5f6-7890-abcd-ef1234567890

# Hủy nếu cần (dừng ở điểm kiểm tra kế tiếp: giữa hai file / trước lời gọi LLM tiếp theo)
curl -s -X POST -H "Authorization: Bearer $AGENT_API_TOKEN" \
  http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890/cancel | jq
```

> `watch` chạy lệnh trong shell con: `$AGENT_API_TOKEN` phải đã được `export` (dòng `set -a; . ./.env.secrets; set +a` ở Bước 5 làm việc đó).
>
> Mặc định chỉ một workflow chạy tại một thời điểm (`WORKFLOW_CONCURRENCY=1`); workflow gửi thêm nằm ở `pending` với `queue_position` = vị trí trong hàng đợi (tối đa `WORKFLOW_MAX_QUEUE` run chờ, vượt → `429`) — xem [Hàng đợi workflow](#hàng-đợi-workflow-workflow_concurrency).

### Bước 8 — Thiết lập Open WebUI Tools (tùy chọn)

1. Mở [http://localhost:8085](http://localhost:8085)
2. Vào **Admin Panel → Tools → "+"**
3. Dán nội dung `open-webui-tools/yan_knowledge_base.py` → **Save**
4. Lặp lại cho `open-webui-tools/yan_agent_workflow.py`
5. Mở **Valves** của từng tool, dán token: `rag_api_token` = `RAG_API_TOKEN` (tool `yan_knowledge_base`), `agent_api_token` = `AGENT_API_TOKEN` (tool `yan_agent_workflow`) — lấy giá trị bằng lệnh `sed` ở [Xác thực API bằng token](#xác-thực-api-bằng-token)
6. Bật tool trong **Model Settings → Tools**

> **Tool không tự cập nhật:** Open WebUI lưu bản tool được dán tay, nên sau khi pull code mới phải dán lại cả hai file (hiện là `yan_knowledge_base` 1.3.0 và `yan_agent_workflow` 2.2.0). Giá trị Valve đã lưu từ bản cũ (vd. `timeout` 120, URL `localhost` / `host.docker.internal`) **giữ nguyên** tới khi sửa tay trong **Valves** — xem [mục 13](#13-open-webui--custom-tools).

### Nâng cấp bản cài cũ — chuyển secret sang .env.secrets

Chỉ dành cho máy đã chạy rag-agent-platform **trước** khi có `.env.secrets` (cài mới: chỉ cần [Bước 1b](#bước-1b--tạo-secrets-envsecrets)). Trước đây `NEO4J_PASSWORD` và `WATCHTOWER_HTTP_API_TOKEN` nằm trong `.env` — file được commit — nên giá trị cũ **vẫn còn trong lịch sử git** và phải coi là đã lộ: đổi **cả hai**. Làm đúng thứ tự dưới đây (bước 5 recreate `neo4j`/`rag-api`/`watchtower` — chờ workflow đang chạy xong trước):

1. **Sao lưu `.env` TRƯỚC khi `git pull`** — bản mới xóa hai giá trị secret khỏi `.env`, nên bản sao lưu là nơi duy nhất còn mật khẩu Neo4j hiện tại (`.gitignore` đã chặn `.env.*`, file không bị commit nhầm):
   ```bash
   cp -p .env .env.pre-secrets.bak && chmod 600 .env.pre-secrets.bak
   ```
2. **Pull code mới.** Nếu `git pull` từ chối vì `.env` có thay đổi cục bộ (`would be overwritten by merge`), bỏ thay đổi của `.env` (đã sao lưu) rồi pull lại; sau đó chép lại các chỉnh sửa **không bí mật** của bạn (model, timeout…) từ bản sao lưu — **không** chép lại hai dòng secret:
   ```bash
   git pull || { git checkout -- .env && git pull; }
   # So sánh, ẩn hai dòng secret khỏi màn hình:
   diff .env.pre-secrets.bak .env | grep -v -E '^[<>] *(NEO4J_PASSWORD|WATCHTOWER_HTTP_API_TOKEN)='
   ```
3. **Tạo `.env.secrets`** với mật khẩu Neo4j và token watchtower **mới**:
   ```bash
   scripts/init-secrets.sh
   ```
   Script bỏ qua biến `NEO4J_PASSWORD` còn export trong shell (vd. từng `source .env`) — luôn sinh mật khẩu mới, trừ khi đặt tường minh `KEEP_NEO4J_PASSWORD` (xem "Giữ tạm" bên dưới).
4. **Đổi (rotate) cả hai secret** vì giá trị cũ còn trong lịch sử git:
   - *Token watchtower*: bước 3 đã sinh token mới; token cũ hết hiệu lực khi watchtower được recreate ở bước 5.
   - *Mật khẩu Neo4j*: volume `neo4j_data` vẫn dùng mật khẩu cũ (`NEO4J_AUTH` chỉ áp dụng cho volume rỗng), nên phải đổi **trong DB** sang `NEO4J_PASSWORD` mới của `.env.secrets` — chạy khi container neo4j đang chạy (container cũ từ trước khi pull là được; nếu đã dừng: `docker compose up -d neo4j`):
     ```bash
     NEO4J_OLD_PASSWORD="$(sed -n 's/^NEO4J_PASSWORD=//p' .env.pre-secrets.bak | tail -n 1)" \
       scripts/rotate-neo4j-password.sh
     ```
     Giá trị trong `.env` cũ có nháy bao ngoài thì bỏ nháy — hoặc chạy `scripts/rotate-neo4j-password.sh` không kèm biến và nhập mật khẩu cũ khi được hỏi (không hiện ra màn hình). Script chạy `ALTER CURRENT USER SET PASSWORD FROM … TO …` bằng `cypher-shell` trong container, truyền mật khẩu qua biến môi trường/stdin (không qua tham số dòng lệnh).
5. **Khởi động lại stack** với cấu hình mới, kiểm tra, rồi xóa bản sao lưu (chứa secret cũ, nay đã vô hiệu):
   ```bash
   docker compose up -d
   docker compose ps neo4j          # chờ tới khi neo4j "healthy" (JVM khởi động mất vài chục giây)
   curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/graph/status | jq .connected        # → true
   rm .env.pre-secrets.bak
   ```

> **Giữ tạm mật khẩu Neo4j cũ** (khi chưa đổi được ngay, vd. không chạy được `cypher-shell`): ở bước 3 truyền mật khẩu cũ qua biến riêng `KEEP_NEO4J_PASSWORD` — `KEEP_NEO4J_PASSWORD="$(sed -n 's/^NEO4J_PASSWORD=//p' .env.pre-secrets.bak | tail -n 1)" scripts/init-secrets.sh` — rồi bỏ qua phần Neo4j ở bước 4; stack chạy ngay với volume cũ. Mật khẩu đó vẫn nằm trong lịch sử git nên **phải đổi sớm**. Vì `init-secrets.sh` không bao giờ ghi đè file đã có, đưa mật khẩu mới vào bằng cách đổi tên file cũ:
> ```bash
> mv .env.secrets .env.secrets.old      # .gitignore chặn .env.secrets.*
> scripts/init-secrets.sh               # file mới: mật khẩu Neo4j + token watchtower mới
> NEO4J_OLD_PASSWORD="$(sed -n 's/^NEO4J_PASSWORD=//p' .env.secrets.old | tail -n 1)" scripts/rotate-neo4j-password.sh
> docker compose up -d && rm .env.secrets.old
> ```
> Mật khẩu cũ chứa ký tự không an toàn cho file env (`/`, `$`, `#`, nháy, khoảng trắng…) thì `init-secrets.sh` từ chối giữ — dùng luồng chính ở trên.
>
> Đổi secret là đủ để vô hiệu giá trị cũ; xóa hẳn khỏi lịch sử git (`git filter-repo`, force-push) là tùy chọn và không thu hồi được các bản clone/fork đã có.

### Nâng cấp lên bản có xác thực token

Dành cho máy đã chạy bản trước khi `rag-api`/`agent-api` có Bearer token, container non-root và hybrid search (đã có `.env.secrets` — nếu chưa, làm [mục trên](#nâng-cấp-bản-cài-cũ--chuyển-secret-sang-envsecrets) trước). Rebuild sẽ restart agent-api: workflow đang chạy/chờ được **tự chạy tiếp** sau khi khởi động lại (`WORKFLOW_RESUME_ON_RESTART`), nhưng an toàn nhất vẫn là chờ chúng xong.

1. **Pull code rồi bổ sung token** — script nối thêm `RAG_API_TOKEN` và `AGENT_API_TOKEN` (giá trị mới) vào cuối `.env.secrets` cũ, không đụng giá trị đã có:
   ```bash
   git pull
   scripts/init-secrets.sh
   ```
2. **Giao quyền thư mục dữ liệu cho uid 10001** (container nay chạy non-root; thư mục cũ thường thuộc root):
   ```bash
   mkdir -p data/memory data/artifacts && sudo chown -R 10001:10001 data/memory data/artifacts
   ```
3. **Rebuild** (image nay cài dependency từ `requirements.lock` có hash):
   ```bash
   docker compose up -d --build
   ```
4. **Dán token vào client:** UI `/ui` hỏi `AGENT_API_TOKEN` ở lần gọi đầu (nút 🔑 Token); Open WebUI: dán lại hai file tool (bản mới có Valve token) rồi đặt Valve `rag_api_token` / `agent_api_token` — xem [Bước 8](#bước-8--thiết-lập-open-webui-tools-tùy-chọn). Script/cron tự viết gọi API thì thêm header `Authorization: Bearer …`. Đang mở UI qua IP/tên máy trong LAN (`BIND_ADDR=0.0.0.0`) thì thêm IP/tên đó vào `AGENT_ALLOWED_HOSTS` trong `.env` rồi `docker compose up -d agent-api`.
5. **Reset-ingest MỘT LẦN cho mỗi project** để bật hybrid search (dense + sparse) và chunking mới — trước đó collection cũ vẫn chạy nhưng chỉ dense. Reset là blue/green nên index cũ giữ nguyên nếu có lỗi:
   ```bash
   set -a; . ./.env.secrets; set +a
   curl -s -X POST http://localhost:8090/reset-ingest \
     -H "Authorization: Bearer $RAG_API_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"project": "myproject"}' | jq '{status, index_format, reset_applied, failed_batches, batch_error}'
   ```
   Kết quả đúng: `index_format: "hybrid"`, `reset_applied: true`. Lặp lại cho từng project (`GET /projects` liệt kê tên).

---

## 7. Biến môi trường chi tiết

> **Lưu ý nguồn chuẩn (D6):** File `.env` đang chạy là **nguồn sự thật duy nhất**. Các giá trị ví dụ trong tài liệu này (model, `RAG_TOP_K`, `CHUNK_OVERLAP`, `UPSERT_BATCH_SIZE`…) mang tính minh hoạ và **có thể khác** `.env` thực tế — khi lệch nhau, hãy tin `.env`. Xem nhanh cấu hình runtime bằng `curl -s localhost:8090/health | jq` và `curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" localhost:8091/agents | jq`.
>
> **Thư mục runtime (D8):** Trước lần `docker compose up` đầu tiên, tạo sẵn các thư mục mount để tránh Docker tự tạo (có thể bị root sở hữu trên Linux):
> ```bash
> mkdir -p ./data/raw ./data/memory/episodic ./data/artifacts
> sudo chown -R 10001:10001 ./data/memory ./data/artifacts   # agent-api chạy bằng uid 10001, cần quyền ghi
> ```
>
> **Wiring biến (C1):** cấu hình thường đi qua khối `environment:` — mỗi service chỉ nhận đúng các key trong khối đó. `env_file:` **chỉ** dùng cho file secret `.env.secrets` (D1b, xem [Nhóm Secrets](#nhóm-secrets-envsecrets)). Thêm biến mới vào code thì phải thêm `NAME: ${NAME:-<default>}` vào `environment:` của service tương ứng (secret thì thêm vào `.env.secrets.example` + `scripts/init-secrets.sh`); `tests/test_config_wiring.py` quét code agent-api/rag-api và fail nếu thiếu, đồng thời kiểm tra mọi `${VAR}` không có default trong compose đều có trong `.env`, `.env` không chứa giá trị secret và mỗi secret chỉ tới đúng service dùng nó.

### Nhóm truy cập mạng & chung

| Biến | Mặc định | Mô tả |
|---|---|---|
| `BIND_ADDR` | `127.0.0.1` | Địa chỉ host publish cổng của `agent-api` (8091) và Open WebUI (`OPEN_WEBUI_PORT`). `0.0.0.0` = mở cho LAN — khi đó cần `WEBUI_AUTH=true`, và agent-api **từ chối khởi động** nếu `AGENT_API_TOKEN` rỗng (compose cũng truyền biến này vào agent-api để kiểm tra). Hạ tầng (ollama, qdrant, neo4j, rag-api, watchtower) luôn chỉ bind `127.0.0.1` |
| `AGENT_ALLOWED_HOSTS` | `localhost,127.0.0.1,agent-api` | Thành `ALLOWED_HOSTS` của agent-api: Host header được chấp nhận (chống DNS rebinding), sai → `400`. `*` = mọi host, `*.example.com` = mọi subdomain. `BIND_ADDR=0.0.0.0` và mở UI bằng IP/tên máy LAN → thêm IP/tên đó (vd. `localhost,127.0.0.1,agent-api,192.168.1.20`) |
| `RAG_ALLOWED_HOSTS` | `localhost,127.0.0.1,rag-api` | Thành `ALLOWED_HOSTS` của rag-api (cùng ý nghĩa). Container khác gọi rag-api bằng tên service `rag-api` |
| `TZ` | `Asia/Ho_Chi_Minh` | Múi giờ cho `deunhealth` và `watchtower` (quyết định giờ chạy `WATCHTOWER_SCHEDULE`; thiếu TZ = UTC) |
| `OPEN_WEBUI_PORT` | `8085` | Cổng Open WebUI (cả trong container lẫn trên host) |
| `WEBUI_AUTH` | `false` | Bật đăng nhập cho Open WebUI — **bắt buộc `true` nếu `BIND_ADDR=0.0.0.0`** |

### Nhóm Ollama

| Biến | Mặc định | Mô tả |
|---|---|---|
| `OLLAMA_HOST` | `0.0.0.0` | Interface Ollama lắng nghe |
| `OLLAMA_ORIGINS` | `*` | CORS origins cho Ollama API |
| `OLLAMA_CONTEXT_LENGTH` | `32768` | Context window (tokens) cho mọi LLM call trong agent-api |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Số model giữ đồng thời trong VRAM/RAM. Workflow được thiết kế cho **một slot**: giữ `1` cùng `WORKFLOW_CONCURRENCY=1` |
| `OLLAMA_NUM_PARALLEL` | `1` | Số request Ollama xử lý song song |
| `OLLAMA_KEEP_ALIVE` | `5m` | Thời gian giữ model trong bộ nhớ sau request cuối |
| `OLLAMA_REQUEST_TIMEOUT` | `1200` (agent-api) / `600` (rag-api) | Timeout (giây) httpx cho mỗi lần gọi LLM — agent-api: mọi agent step; rag-api: chat model của `/ask` **và** LLM trích xuất thực thể lúc ingest (`GRAPH_ENTITY_EXTRACTION=true`). ChatOllama gọi Ollama ở chế độ stream nên đây là giới hạn thời gian tới **token đầu tiên** (gồm cả load/swap model và xử lý prompt) và **khoảng lặng giữa hai chunk**, không phải tổng thời gian sinh. `<= 0` = không giới hạn. Timeout này nay mới thực sự được áp dụng (trước đây ChatOllama 0.3.x bỏ qua kwarg `request_timeout` nên timeout là vô hạn) — máy chậm/chạy CPU có thể phải tăng giá trị |
| `OLLAMA_FLASH_ATTENTION` | `1` | Bật Flash Attention (tăng tốc trên GPU hỗ trợ) |

### Nhóm Models

| Biến | Mô tả |
|---|---|
| `EMBEDDING_MODEL` | Model embedding cho Qdrant |
| `CHAT_MODEL` | Model chat cho rag-api `/ask` |
| `CODING_PLANNER_MODEL` | Model nhẹ lập kế hoạch danh sách file |
| `BA_MODEL` | BA agent — phân tích nghiệp vụ |
| `PM_MODEL` | PM agent — quản lý dự án |
| `SA_MODEL` | SA agent — kiến trúc giải pháp |
| `TA_MODEL` | TA agent — kiến trúc kỹ thuật |
| `DA_MODEL` | DA agent — phân tích dữ liệu |
| `TL_MODEL` | Team Lead agent — lập kế hoạch task |
| `FE_MODEL` | FE agent — frontend code |
| `MOBILE_MODEL` | Mobile agent — mobile code |
| `BE_MODEL` | BE agent — backend code |
| `DBA_MODEL` | DBA agent — database schema |
| `TECH_LEAD_MODEL` | Tech Lead agent — code review |
| `DEVSECOPS_MODEL` | DevSecOps agent — infra / CI-CD |
| `DESIGNER_MODEL` | Designer agent — UI/UX |
| `TESTER_MODEL` | Tester agent — test cases |
| `CLARIFIER_MODEL` | Clarifier agent — gap analysis |

### Nhóm RAG API

| Biến | Mặc định | Mô tả |
|---|---|---|
| `RAW_DATA_DIR` | `/data/raw` | Thư mục chứa tài liệu cần ingest |
| `QDRANT_URL` | `http://qdrant:6333` | URL Qdrant REST API |
| `COLLECTION_NAME` | `yan_raw_docs` | Tiền tố tên collection: `yan_raw_docs__{project}` |
| `CHUNK_SIZE` | `1000` | Kích thước chunk khi chia tài liệu (đơn vị theo `CHUNK_LENGTH_UNIT`). Markdown tách theo heading trước, code theo splitter của ngôn ngữ, PDF gộp trang rồi mới cắt |
| `CHUNK_OVERLAP` | `200` | Overlap giữa các chunk kề nhau (cùng đơn vị) |
| `CHUNK_LENGTH_UNIT` | `chars` | Đơn vị của `CHUNK_SIZE`/`CHUNK_OVERLAP`: `chars` (như trước) hoặc `tokens` (ước lượng offline, không tải tokenizer). Đổi chunking → chạy `/reset-ingest` |
| `EMBED_QUERY_INSTRUCTION` | *(rỗng = mặc định)* | Instruction gắn vào **câu hỏi** khi embed (kiểu Qwen3-Embedding: `Instruct: …\nQuery: …`); tài liệu embed nguyên văn nên đổi biến này **không** cần re-ingest. Rỗng = instruction mặc định (tìm tài liệu kỹ thuật/code trả lời câu hỏi); `off` (hoặc `none`) = tắt cho model embedding không dùng instruction |
| `RAG_CANDIDATE_POOL` | `30` | Số ứng viên mỗi nhánh hybrid (dense, sparse) trước khi gộp RRF, và tổng ứng viên đưa vào rerank (tối thiểu = `top_k`) |
| `RAG_SCORE_THRESHOLD` | `0` | Ngưỡng cosine dense; ứng viên dưới ngưỡng bị loại **trước** rerank. `0` = tắt. Mọi hit dưới ngưỡng → `/ask` trả "không đủ context", không gọi LLM |
| `RERANKER_URL` | *(rỗng)* | URL reranker cục bộ (cross-encoder, vd. bge-reranker-v2-m3) — rỗng = không rerank. rag-api không tự tải model. Lỗi reranker → giữ thứ tự RRF (log cảnh báo + metric) |
| `RERANKER_API` | `tei` | Giao thức: `tei` (text-embeddings-inference, gọi `{RERANKER_URL}/rerank`) hoặc `jina` (API kiểu Jina/Cohere của llama.cpp, vLLM, Infinity — `RERANKER_URL` là URL đầy đủ của endpoint, vd. `http://reranker:8080/v1/rerank`) |
| `RERANKER_MODEL` | *(rỗng)* | Tên model gửi kèm request (giao thức `jina`) |
| `RERANKER_TIMEOUT` | `15` | Timeout (giây) mỗi lần gọi reranker |
| `RERANK_SCORE_THRESHOLD` | *(rỗng = tắt)* | Ngưỡng điểm reranker sau rerank — thang điểm tùy reranker (logit hoặc 0..1) |
| `UPSERT_BATCH_SIZE` | `64` | Số vector upsert vào Qdrant mỗi batch |
| `RAG_TOP_K` | `5` | Số chunk trả về mỗi query (default) |
| `INGEST_EMBED_WORKERS` | `1` | Số request embed asyncio đồng thời khi ingest |
| `INGEST_EMBED_RETRIES` | `3` | Số lần retry khi embed một batch lúc ingest lỗi (OOM / HTTP tạm thời) |
| `RAG_TIMEOUT` | `600` | Ở rag-api: timeout (giây) mỗi lần gọi Ollama `/api/embed` — cả embed câu hỏi (`/ask`, `/retrieve`) lẫn từng batch lúc ingest (trước đây ingest dùng cứng 600 s). Cùng biến với agent-api, xem bên dưới |
| `GRAPH_ENABLED` | `true` | Bật Neo4j graph enrichment (`false` = rag-api không chạm tới Neo4j) |
| `GRAPH_ENTITY_EXTRACTION` | `false` | LLM extract entity khi ingest (chậm hơn nhưng tăng độ phong phú graph), theo cửa sổ ~6.000 ký tự phủ **toàn bộ** tài liệu. Chỉ áp cho chunk **mới** — bật sau lần ingest đầu thì chạy `/reset-ingest` để trích xuất cho chunk đã có |

`RAG_API_TOKEN` (secret, trong `.env.secrets`) bật Bearer auth của rag-api — xem [Nhóm Secrets](#nhóm-secrets-envsecrets). Đổi các biến truy hồi (`EMBED_QUERY_INSTRUCTION`, `RAG_CANDIDATE_POOL`, `RERANKER_*`, ngưỡng…) thì đo lại bằng [`eval/run_retrieval_eval.py`](eval/README.md) (recall@k, MRR).

### Nhóm Agent API

| Biến | Mặc định | Mô tả |
|---|---|---|
| `RAG_RETRIEVE_TIMEOUT` | `30` | Timeout (giây) của mỗi lần agent gọi rag-api `POST /retrieve` (chỉ embed câu hỏi + search, nên ngắn) |
| `RAG_TIMEOUT` | `600` | Ở agent-api: chỉ còn là fallback khi `RAG_RETRIEVE_TIMEOUT` rỗng/không đặt (compose luôn đặt `RAG_RETRIEVE_TIMEOUT`) |
| `MAX_FILES_PER_ROLE` | `6` | Số file tối đa mỗi coding agent sinh trong 1 workflow |
| `CLARIFIER_REGEN_LOOPS` | `1` | Số vòng lặp Clarifier re-generation (0 = tắt) |
| `WORKFLOW_MAX_SECONDS` | `7200` | Ngân sách thời gian tổng của một workflow (giây) — mặc định 2 giờ, `0` = không giới hạn. Kiểm tra giữa các node **và** giữa các file / trước mỗi lời gọi LLM; hết giờ → dừng với output một phần, `error` có `[Timeout: vượt Ns, dừng sớm]`. Cũng áp cho `POST /agent/{role}` (hết giờ → `504`) |
| `WORKFLOW_CONCURRENCY` | `1` | Số workflow chạy đồng thời; workflow khác nằm `pending` trong hàng đợi FIFO. Giữ `1` (Ollama chỉ có một slot, một model nạp sẵn) — xem [Hàng đợi workflow](#hàng-đợi-workflow-workflow_concurrency) |
| `WORKFLOW_MAX_QUEUE` | `20` | Số run tối đa đang **chờ** trong hàng đợi (workflow + `POST /agent/{role}`); đầy → `429` (header `Retry-After`). `0` = không giới hạn |
| `MAX_REQUEST_BYTES` | `1048576` | Kích thước body request tối đa (byte, 1 MiB); vượt → `413`. `<= 0` = tắt |
| `WORKFLOW_RESUME_ON_RESTART` | `true` | agent-api khởi động lại khi còn run `pending`/`running` → xếp hàng lại và **chạy tiếp** từ bước chưa xong (bỏ qua bước đã xong). `false` = đánh dấu `failed` như trước |
| `WORKFLOW_MAX_RESUME_ATTEMPTS` | `2` | Số lần tự chạy tiếp tối đa của một run (chống vòng lặp crash → restart); quá số lần → `failed` với lỗi `Bị gián đoạn do agent-api khởi động lại — đã hết số lần tự chạy tiếp` |
| `WORKFLOW_RUNS_LOG_MAX_BYTES` | `5242880` | Xoay vòng `workflow_runs.jsonl` khi file đạt kích thước này (byte, 5 MiB). `<= 0` = không xoay vòng |
| `WORKFLOW_RUNS_LOG_BACKUPS` | `3` | Số bản cũ giữ lại (`workflow_runs.jsonl.1` … `.N`); `0` = xóa file khi đầy |
| `LLM_MAX_RETRIES` | `3` | Số lần **thử lại** tối đa mỗi lời gọi LLM khi lỗi hạ tầng (mất kết nối, timeout, HTTP 5xx); lỗi khác không thử lại |
| `LLM_RETRY_BASE_SECONDS` | `2` | Backoff gốc (giây): chờ ~base·2ⁿ, jitter ±50%, tối đa 60 s một lần chờ |
| `LLM_CIRCUIT_BREAKER_THRESHOLD` | `3` | Số lời gọi LLM **liên tiếp** vẫn lỗi hạ tầng (sau khi hết retry) để mở circuit breaker → workflow dừng với `status = "failed"`; `POST /agent/{role}` trả `503`. `<= 0` = tắt |
| `FILEGEN_CONTEXT_TOKENS` | `3000` | Ngân sách (token ước lượng) của khối context riêng mỗi file code: đề bài, TL task, đoạn SA/DBA liên quan, upstream, chunk RAG |
| `FILEGEN_RAG_TOP_K` | `2` | Số chunk RAG truy vấn riêng cho mỗi file code |
| `PLANNER_CONTEXT_TOKENS` | `3500` | Ngân sách token context gửi planner danh sách file |
| `PLANNER_INPUT_TOKENS` | `600` | Ngân sách token phần đề bài trong prompt planner |
| `WORKFLOW_DB_PATH` | `/data/memory/workflows.sqlite3` | File SQLite lưu trạng thái workflow — nằm trong volume `./data/memory` nên còn sau restart / rebuild. Xem [Lưu trạng thái workflow](#lưu-trạng-thái-workflow-sqlite-và-khôi-phục-sau-restart) |
| `PLANNER_NUM_PREDICT` | `2048` | Trần token (`num_predict`) cho planner JSON danh sách file. Ghi chú chung cho ba biến `*_NUM_PREDICT` ở dòng `REPORT_NUM_PREDICT` |
| `FILEGEN_NUM_PREDICT` | `8192` | Trần token cho mỗi lần sinh một file code |
| `REPORT_NUM_PREDICT` | `16384` | Trần token cho báo cáo Markdown (gọi LLM một lần) của mỗi agent. **Ba biến `*_NUM_PREDICT`:** giá trị env là ngân sách cho **phần trả lời**. Lời gọi có thinking (model thuộc danh sách reasoning: `qwen3*`, `north-mini-code*`, `gemma4*`, `deepseek-r1*`, `qwq*`, `phi4-reasoning*`…, hoặc `FILEGEN_THINK=true`) được nhân ×2 vì token suy luận tính chung ngân sách `num_predict`; kết quả kẹp tối đa ở context window (`OLLAMA_CONTEXT_LENGTH`). `0` hoặc âm = không đặt trần. Với model mặc định (mọi agent model đều là reasoning) và `OLLAMA_CONTEXT_LENGTH=32768`, trần thực tế là 16384 token mỗi file và 32768 mỗi báo cáo; chỉ planner (`granite4.1:8b`) dùng đúng 2048. Chạm trần → log cảnh báo `chạm trần ...` |
| `FILEGEN_THINK` | *(rỗng)* | Bật/tắt thinking khi sinh file code. Chỉ nhận `true`/`false` (không phân biệt hoa thường); giá trị khác bị bỏ qua kèm log cảnh báo. Rỗng = theo mặc định của model. Chỉ áp cho lời gọi sinh từng file (không áp cho planner hay báo cáo). Model không hỗ trợ thinking mà đặt `true` thì mọi file sẽ báo lỗi |
| `MEMORY_DIR` / `ARTIFACT_DIR` | `/data/memory` / `/data/artifacts` | Cố định trong compose, khớp volume `./data/memory` và `./data/artifacts` (thư mục host phải ghi được bởi uid 10001) |

`AGENT_API_TOKEN` (Bearer của chính agent-api) và `RAG_API_TOKEN` (gửi kèm khi gọi rag-api) là secret trong `.env.secrets` — xem [Nhóm Secrets](#nhóm-secrets-envsecrets). `BIND_ADDR` và `ALLOWED_HOSTS` (từ `AGENT_ALLOWED_HOSTS`) xem [Nhóm truy cập mạng](#nhóm-truy-cập-mạng--chung).

### Nhóm Neo4j

| Biến | Mặc định | Mô tả |
|---|---|---|
| `NEO4J_URI` | `bolt://neo4j:7687` | Bolt URI kết nối Neo4j |
| `NEO4J_USERNAME` | `neo4j` | Username Neo4j (user admin khởi tạo của image neo4j luôn là `neo4j`) |
| `NEO4J_PASSWORD` | *(trong `.env.secrets`)* | Password Neo4j — secret, xem [Nhóm Secrets](#nhóm-secrets-envsecrets) |
| `NEO4J_DATABASE` | `neo4j` | Tên database |

### Nhóm Secrets (`.env.secrets`)

Không nằm trong `.env` (file được commit). Tạo bằng `scripts/init-secrets.sh` ([Bước 1b](#bước-1b--tạo-secrets-envsecrets)); mẫu + chú thích: `.env.secrets.example`. Compose nạp file qua `env_file:` (thiếu file → mọi lệnh `docker compose up`/`config` báo lỗi), và mỗi service ghi đè rỗng (`""`) các secret không phải của nó.

| Biến | Service dùng | Mô tả |
|---|---|---|
| `NEO4J_PASSWORD` | `rag-api` | Mật khẩu rag-api dùng để đăng nhập Neo4j (cùng `NEO4J_USERNAME`) |
| `NEO4J_AUTH` | `neo4j` | `neo4j/<NEO4J_PASSWORD>` — mật khẩu khởi tạo của image neo4j, **chỉ** áp dụng ở lần start đầu của volume `neo4j_data` rỗng. Phải khớp `NEO4J_PASSWORD`. Volume đã có dữ liệu: đổi mật khẩu bằng `scripts/rotate-neo4j-password.sh` |
| `WATCHTOWER_HTTP_API_TOKEN` | `watchtower` | Token Bearer cho HTTP API của watchtower (`127.0.0.1:8080/v1/update`, `/v1/metrics`) |
| `RAG_API_TOKEN` | `rag-api`, `agent-api` | Token Bearer của rag-api: mọi route trừ `GET /health`. agent-api gửi kèm khi gọi `/retrieve`; Valve `rag_api_token` của tool `yan_knowledge_base`. Rỗng → rag-api **tắt** xác thực (log cảnh báo) |
| `AGENT_API_TOKEN` | `agent-api` | Token Bearer của agent-api: mọi route trừ `GET /health` và trang `/ui` (+ `/ui/static/*`). UI hỏi token khi gặp `401` (nút 🔑 Token); Valve `agent_api_token` của tool `yan_agent_workflow`. Rỗng + `BIND_ADDR` khác loopback → agent-api từ chối khởi động |

> Giá trị phải dùng được ở cả `env_file` của Compose (interpolate `$`) lẫn `. ./.env.secrets` của bash và regex `NEO4J_AUTH` (tách bằng `/`): **không** đặt trong nháy, không có khoảng trắng, `$`, `#`, nháy, `/`. Giá trị do `init-secrets.sh` sinh là hex 64 ký tự.

### Nhóm phiên bản image

Image bên thứ ba trong `docker-compose.yml` có dạng `<repo>:${<X>_IMAGE_TAG:-<tag mặc định>}` (D4a). Chưa đặt biến (khối comment "Phiên bản image bên thứ ba" trong `.env`) = dùng đúng tag cũ, không đổi gì. Image build local (`rag-api`, `agent-api`) không áp dụng.

| Biến | Mặc định | Image |
|---|---|---|
| `OLLAMA_IMAGE_TAG` | `latest` | `ollama/ollama` |
| `QDRANT_IMAGE_TAG` | `latest` | `qdrant/qdrant` |
| `NEO4J_IMAGE_TAG` | `5-community` | `neo4j` |
| `OPEN_WEBUI_IMAGE_TAG` | `main` | `ghcr.io/open-webui/open-webui` |
| `WATCHTOWER_IMAGE_TAG` | `latest` | `containrrr/watchtower` |
| `DEUNHEALTH_IMAGE_TAG` | `latest` | `qmcgaw/deunhealth` |

**Pin đúng bản đang chạy:**

```bash
docker compose images                                                     # image + tag đang chạy
docker image inspect --format '{{index .RepoDigests 0}}' ollama/ollama:latest   # → ollama/ollama@sha256:…
docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.version"}}' ollama/ollama:latest  # số phiên bản (nếu image có label OCI)
```

Đặt vào `.env` tag phiên bản (`OLLAMA_IMAGE_TAG=0.12.3`) hoặc tag + digest để khóa tuyệt đối (`OLLAMA_IMAGE_TAG=0.12.3@sha256:…` — Docker dùng digest, tag chỉ để người đọc), rồi `docker compose pull && docker compose up -d`.

> - **open-webui / deunhealth:** watchtower chỉ làm mới **đúng tag** đang dùng. Pin tag phiên bản thì tag đó thường không bao giờ được push lại, pin digest thì không bao giờ đổi → không còn tự cập nhật; muốn lên bản mới thì đổi biến rồi `pull` + `up -d`.
> - **ollama / qdrant / neo4j** vốn không được watchtower cập nhật (stateful); pin giúp `docker compose pull` không vô tình nâng phiên bản (định dạng dữ liệu volume có thể đổi giữa các bản).
> - Lần `docker compose up -d` đầu tiên sau thay đổi này có thể recreate `watchtower` và `deunhealth` một lần: chuỗi image đổi từ tag ngầm định sang `:latest` tường minh (cùng một image).

---

## 8. Agent API — tài liệu đầy đủ

**Base URL:** `http://localhost:8091`

**Xác thực:** mọi route trừ `GET /health`, `GET /ui` (`/ui/`) và `/ui/static/*` cần `-H "Authorization: Bearer $AGENT_API_TOKEN"` (thiếu/sai → `401`) — xem [Xác thực API bằng token](#xác-thực-api-bằng-token). Mã lỗi chung: Host header ngoài `ALLOWED_HOSTS` → `400`; body vượt `MAX_REQUEST_BYTES` → `413`; hàng đợi đầy (`WORKFLOW_MAX_QUEUE`) → `429`.

### GET /health

Liveness rẻ (không gọi dịch vụ ngoài), **không cần token** — dùng cho Docker healthcheck.

```bash
curl -s http://localhost:8091/health | jq
```

```json
{
  "status": "ok",
  "ollama_base_url": "http://ollama:11434",
  "rag_api_url": "http://rag-api:8090",
  "agents": 15,
  "workflow_steps": ["ba","pm","sa","ta","designer","tl","fe","mobile","dba","be","da","tech_lead","tester","devsecops","clarifier"]
}
```

### GET /health/ready

Readiness: Ollama (`/api/tags`) trả lời và SQLite đọc được (timeout ngắn). `200 {"status": "ready", "checks": {...}}` hoặc `503 {"status": "not_ready", ...}`.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/health/ready | jq
```

### GET /metrics

Metric Prometheus (text format): workflow theo status, thời lượng từng bước, độ trễ/token/lỗi/retry của lời gọi LLM, số lần circuit breaker mở, độ sâu hàng đợi. Cần token — cấu hình Prometheus với `authorization: {credentials: <AGENT_API_TOKEN>}`.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/metrics | grep '^agent_'
```

### GET /agents

Liệt kê cấu hình tất cả agent: step_id, name, model, depends_on.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/agents | jq
```

```json
{
  "ba": { "step_id": 1, "name": "BA Agent — Business Analysis", "model": "qwen3.6:35b", "depends_on": [] },
  "pm": { "step_id": 2, "name": "PM Agent — Project Management", "model": "qwen3.6:35b", "depends_on": ["ba"] }
}
```

### GET /ui

Giao diện web để theo dõi và tương tác với SDLC workflow. `GET /ui` (và `/ui/`) trả trang `workflow.html`; mọi file trong `agent-api/static/` được phục vụ tại `/ui/static/<đường dẫn>` (thư viện JS vendor: `/ui/static/vendor/<file>`) — UI không tải gì từ CDN. Trang và file tĩnh không cần token; các lời gọi API của trang gửi `Authorization: Bearer <token>` — lần đầu gặp `401` trang hỏi `AGENT_API_TOKEN`, nút **🔑 Token** để đổi/xóa (lưu trong `sessionStorage` của tab).

```
http://localhost:8091/ui
http://localhost:8091/ui?id=<workflow_id>     # mở thẳng một workflow
```

Chi tiết tính năng: [Giao diện theo dõi workflow (/ui)](#giao-diện-theo-dõi-workflow-ui).

### POST /agent/{role}

Chạy đồng bộ một agent đơn lẻ. Hữu ích để test từng role hoặc ghép nối thủ công. Request đi qua **cùng hàng đợi / slot Ollama** với workflow (chờ tới lượt nếu đang có workflow chạy) và chịu cùng ngân sách `WORKFLOW_MAX_SECONDS`. Client ngắt kết nối thì job bị bỏ khỏi hàng đợi / dừng ở điểm kiểm tra kế tiếp.

| HTTP | Khi nào |
|---|---|
| `200` | Bước chạy xong. Kiểm tra `ok`: `false` khi bước thất bại (`error` có lý do). Với coding role (`fe`, `be`, ...) không sinh được file nào, `ok=false` và `output` bắt đầu bằng `[LỖI trong <role>]` kèm section `## ⚠️ File generation errors` liệt kê lỗi từng file |
| `401` | Thiếu/sai `AGENT_API_TOKEN` |
| `404` | `role` không tồn tại |
| `422` | Body không hợp lệ (vd. `user_input` rỗng hoặc quá dài) |
| `429` | Hàng đợi đầy (`WORKFLOW_MAX_QUEUE`) — thử lại sau (`Retry-After`) |
| `500` | Lỗi LLM (timeout, mất kết nối, model chưa pull), hoặc output rỗng sau cả lần retry — ở agent báo cáo, và ở coding role khi planner không lập được kế hoạch file nên rơi về một lời gọi đơn — `detail` chứa lý do |
| `503` | Circuit breaker mở (Ollama lỗi hạ tầng liên tiếp — `LLM_CIRCUIT_BREAKER_THRESHOLD`) |
| `504` | Vượt `WORKFLOW_MAX_SECONDS` |

**Request body:**

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `user_input` | string | ✅ | Mục tiêu hoặc context đầu vào |
| `project` | string\|null | | RAG project filter |
| `extra_context` | string\|null | | Context bổ sung thêm vào prompt |
| `prev_outputs` | object\|null | | Output của các agent trước `{"role": "text"}` |
| `tech_stack` | string[]\|null | | Danh sách tech stack bắt buộc |
| `rag_enabled` | bool | | Có query RAG không (mặc định: true) |
| `rag_top_k` | int | | Số kết quả RAG (mặc định: env `RAG_TOP_K`) |

**Ví dụ — chạy BA agent:**

```bash
curl -s -X POST http://localhost:8091/agent/ba \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Xây dựng hệ thống thanh toán cho marketplace",
    "project": "myproject",
    "rag_enabled": true,
    "rag_top_k": 5
  }' | jq .output
```

**Ví dụ — chạy FE agent với tech_stack cụ thể:**

```bash
curl -s -X POST http://localhost:8091/agent/fe \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Xây dựng trang quản lý đơn hàng cho admin",
    "tech_stack": ["React", "TypeScript", "TanStack Query", "Zustand", "Tailwind CSS"],
    "rag_enabled": false
  }' | jq .output
```

**Ví dụ — chạy SA agent với output BA đã có:**

```bash
BA_OUT=$(curl -s -X POST http://localhost:8091/agent/ba \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user_input": "Xây dựng hệ thống thanh toán", "rag_enabled": false}' | jq -r .output)

curl -s -X POST http://localhost:8091/agent/sa \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{
    \"user_input\": \"Xây dựng hệ thống thanh toán\",
    \"prev_outputs\": {\"ba\": $(echo \"$BA_OUT\" | jq -R -s .)},
    \"tech_stack\": [\"NestJS\", \"PostgreSQL\", \"Redis\", \"Kubernetes\"]
  }" | jq .output
```

**Response:**

```json
{
  "role": "fe",
  "name": "FE Agent — Frontend Engineering",
  "model": "north-mini-code-1.0:q4_K_M",
  "output": "## FE Agent\n\n### FILE: src/pages/OrderManagement.tsx\n```typescript\n...",
  "ok": true,
  "error": null,
  "metrics": {"model": "north-mini-code-1.0:q4_K_M", "duration_s": 412.3, "prompt_eval_count": 5120, "eval_count": 9876, "retries": 0}
}
```

`ok` / `error`: trạng thái có kiểu của bước (không cần dò tiền tố `[LỖI ...]`). `metrics`: số liệu của bước (thời gian, token prompt/completion, số lần retry, model, số lời gọi LLM…).

### POST /workflow/run

Xếp hàng SDLC workflow 15 bước chạy nền (async). Trả về `workflow_id` và `queue_position` ngay lập tức. Workflow chạy khi tới lượt trong [hàng đợi](#hàng-đợi-workflow-workflow_concurrency). Đã có `WORKFLOW_MAX_QUEUE` run đang chờ → `429` (header `Retry-After: 60`), không tạo record.

**Request body:**

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `user_input` | string | ✅ | Mục tiêu kinh doanh / ý tưởng project |
| `project` | string\|null | | RAG project filter |
| `rag_enabled` | bool | | Có query RAG mỗi bước không (mặc định: true) |
| `rag_top_k` | int | | Số kết quả RAG mỗi agent |
| `tech_stack` | string[]\|null | | Danh sách tech stack bắt buộc — binding cho tất cả agents |

**Ví dụ — workflow cơ bản:**

```bash
curl -s -X POST http://localhost:8091/workflow/run \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Xây dựng module quản lý tenant và billing cho SaaS platform đa khách hàng",
    "project": "myproject",
    "rag_enabled": true,
    "rag_top_k": 5
  }' | jq
```

**Ví dụ — workflow với tech_stack đầy đủ:**

```bash
curl -s -X POST http://localhost:8091/workflow/run \
  -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Xây dựng hệ thống checkout và thanh toán cho marketplace B2B",
    "project": "marketplace",
    "rag_enabled": true,
    "rag_top_k": 5,
    "tech_stack": [
      "Backend: NestJS (Node.js, TypeScript)",
      "Frontend: React 18 + TypeScript + TanStack Query v5 + Zustand",
      "Mobile: React Native (Expo)",
      "Database: PostgreSQL 16",
      "Cache: Redis 7",
      "Message Queue: RabbitMQ",
      "Search: Elasticsearch",
      "Infra: Docker, Kubernetes (AWS EKS)",
      "CI/CD: GitHub Actions"
    ]
  }' | jq
```

**Response:**

```json
{
  "workflow_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "pending",
  "queue_position": 2,
  "message": "Workflow đã được xếp hàng. Poll GET /workflow/a1b2c3d4-.../status để kiểm tra trạng thái."
}
```

`queue_position`: vị trí trong hàng đợi, đếm từ 1 (1 = chạy kế tiếp); `null` khi workflow chạy ngay (còn slot trống).

### GET /workflow/{workflow_id}/status

Trạng thái **nhẹ** để poll — không kèm `step_outputs` (có thể vài trăm KB). Response có header `ETag`; gửi lại `If-None-Match: <etag>` → `304 Not Modified` khi không có gì đổi. UI `/ui` dùng endpoint này.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" \
  http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890/status \
  | jq '{status, current_step, progress, failed_steps, stale_steps}'
```

Trường: `status`, `project`, `tech_stack`, `created_at`/`completed_at`, `error`, `queue_position`, `cancel_requested`, `current_step`, `completed_steps`, `failed_steps`, `stale_steps`, `progress` (`{completed, total, percent}`), `steps` (mỗi bước: `role`, `name`, `status` = `pending`\|`running`\|`completed`\|`failed`\|`stale`\|`skipped`, `error`, `metrics`, `output_chars`, `static_check_count`), `artifacts`, `revision`, `resume_attempts`.

### GET /workflow/{workflow_id}

Toàn bộ record của workflow (kể cả `step_outputs`) — dùng khi cần output; poll định kỳ thì dùng `/status` ở trên. Trạng thái đọc từ SQLite nên phản ánh tiến trình thật (ghi lại sau mỗi agent) và vẫn đọc được sau khi agent-api restart.

```bash
# Xem status
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq .status

# Xem output của bước BA
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '.step_outputs.ba'

# Xem output của Clarifier (kết quả kiểm tra cuối)
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '.step_outputs.clarifier'

# Xem danh sách bước đã hoàn thành
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '.completed_steps'

# Kiểm tra lỗi nếu có
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '.error'

# Các bước lỗi (output bắt đầu bằng [LỖI ...])
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '.failed_steps'

# Vị trí hàng đợi / trạng thái hủy
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | jq '{status, queue_position, cancel_requested}'
```

**Các trường chính của response:**

| Trường | Mô tả |
|---|---|
| `status` | `pending` \| `running` \| `completed` \| `failed` \| `cancelled` |
| `step_outputs` | `{role: markdown output}` của các bước đã chạy |
| `completed_steps` | Danh sách role đã chạy xong (theo thứ tự) |
| `failed_steps` | Role chạy xong nhưng output là lỗi (`[LỖI trong {role}]...`) |
| `error` | Tóm tắt lỗi (bước lỗi, timeout, bị hủy, bị gián đoạn) hoặc `null` |
| `artifacts` | `{role: [metadata file]}` — giống `GET /workflow/{id}/artifacts` |
| `queue_position` | Vị trí trong hàng đợi khi `pending` (1 = chạy kế tiếp); `null` khi không còn xếp hàng (sắp chạy, đang chạy hoặc đã kết thúc) |
| `cancel_requested` | `true` khi đã gửi yêu cầu hủy cho run đang chạy — workflow dừng ở điểm kiểm tra kế tiếp |
| `step_errors` | `{role: lỗi}` của các bước thất bại (lỗi có kiểu, không cần parse `[LỖI ...]`) |
| `step_metrics` | `{role: {model, duration_s, prompt_eval_count, eval_count, retries, ...}}` — số liệu từng bước |
| `static_checks` | `{role: [finding...]}` — kết quả kiểm tra tĩnh offline trên file sinh ra (cũng hiện ở section `## ⚠️ Static checks` của output) |
| `stale_steps` | Bước có output dựa trên input cũ: một role nó phụ thuộc đã được Clarifier regen nhưng chính nó không được chạy lại (hoặc regen lỗi) |
| `current_step` | Bước đang chạy (`null` khi chờ / đã kết thúc) |
| `revision` / `resume_attempts` | Số lần record được ghi (dùng cho ETag) / số lần đã tự chạy tiếp sau restart |
| `created_at` / `completed_at` | ISO-8601 UTC |

**Trạng thái workflow:** `pending → running → completed | failed | cancelled`

| Status | Ý nghĩa |
|---|---|
| `pending` | Đã xếp hàng, chưa bắt đầu (xem `queue_position`) |
| `running` | LangGraph đang thực thi các bước (bao gồm cả Clarifier regen loop) |
| `completed` | Hoàn tất toàn bộ + Clarifier regen loop (có thể kèm một vài bước lỗi trong `failed_steps`). Vượt `WORKFLOW_MAX_SECONDS` cũng kết thúc `completed` nhưng dừng sớm (bỏ qua regen loop), `error` có `[Timeout: vượt Ns, dừng sớm]` |
| `failed` | Lỗi không xử lý được — kiểm tra trường `error`. Các thông báo cố định: `Workflow dừng: Ollama lỗi hạ tầng liên tiếp (circuit breaker mở): …` (lỗi hạ tầng LLM liên tiếp vượt `LLM_CIRCUIT_BREAKER_THRESHOLD`), `Bị gián đoạn do agent-api khởi động lại` (run đang chạy/xếp hàng lúc restart khi `WORKFLOW_RESUME_ON_RESTART=false`, hoặc bản ghi hỏng), `Bị gián đoạn do agent-api khởi động lại — đã hết số lần tự chạy tiếp` (vượt `WORKFLOW_MAX_RESUME_ATTEMPTS`), `Không đọc được bản ghi workflow từ store — workflow không được chạy` (record trong SQLite hỏng/không đọc được lúc worker nhận slot — không node nào chạy), `Workflow dừng bất thường do lỗi hệ thống (<ExceptionType>)` (worker thoát bất thường; hậu tố là tên loại exception nếu có) |
| `cancelled` | Bị hủy qua `POST /workflow/{id}/cancel` — `error = "Đã hủy theo yêu cầu người dùng"`; output các bước đã xong vẫn giữ nguyên |

> Nếu một bước gặp lỗi LLM (timeout, model chưa pull, coding agent không sinh được file nào, agent báo cáo trả về output **rỗng** sau cả lần retry...), hệ thống ghi `[LỖI trong <role>]...` vào `step_outputs`, thêm role vào `failed_steps` và tóm tắt vào trường `error`, nhưng **workflow vẫn tiếp tục** các bước kế tiếp. Trong Clarifier regen loop: bước regen lỗi **giữ nguyên** output + artifact của lần chạy trước; bước từng lỗi mà regen thành công được gỡ khỏi `failed_steps` và khỏi tóm tắt trong `error`.

### POST /workflow/{workflow_id}/cancel

Hủy một workflow chưa kết thúc.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" -X POST http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890/cancel | jq
```

| Trạng thái lúc hủy | Kết quả | Response |
|---|---|---|
| `pending` (đang chờ) | Bị hủy ngay, không bao giờ chạy | 200 `{"workflow_id": "...", "status": "cancelled"}` |
| `running` | Lời gọi LLM đang chạy **chạy nốt** (không ngắt được giữa chừng), rồi workflow dừng ở điểm kiểm tra kế tiếp — giữa hai file của coding role, trước lời gọi LLM / lần retry tiếp theo, hoặc giữa hai bước — với `status = "cancelled"`. Trong lúc chờ, `GET /workflow/{id}` trả `cancel_requested: true` | 200 `{"workflow_id": "...", "status": "running"}` |
| Không tồn tại | — | 404 |
| Đã kết thúc (`completed` / `failed` / `cancelled`) | — | 409 |

Workflow bị hủy có `status = "cancelled"` và `error = "Đã hủy theo yêu cầu người dùng"`; output của các bước đã xong vẫn được giữ và xem được bình thường (kể cả artifact). Yêu cầu hủy đã được chấp nhận (200) thì kết quả cuối luôn là `cancelled`.

### GET /workflows

Liệt kê workflow gần nhất (mới nhất trước) — mặc định 50, thêm `?limit=N` (1–500) để xem nhiều hơn. `completed_steps` ở đây là **số** bước đã xong.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflows | jq '.workflows[] | {workflow_id, status, completed_steps, created_at, completed_at}'

# 200 workflow gần nhất
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflows?limit=200" | jq .count
```

```json
{
  "count": 1,
  "workflows": [
    {
      "workflow_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "status": "completed",
      "project": "myproject",
      "completed_steps": 15,
      "total_steps": 15,
      "created_at": "2026-06-06T10:00:00+00:00",
      "completed_at": "2026-06-06T10:30:42+00:00"
    }
  ]
}
```

### GET /workflow/{workflow_id}/artifacts

Liệt kê các file code đã được trích xuất và lưu vào disk.

```bash
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/a1b2c3d4-e5f6-7890-abcd-ef1234567890/artifacts | jq
```

```json
{
  "workflow_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "artifacts": {
    "fe": [
      {"path": "fe/_output.md", "filename": "_output.md", "language": "markdown", "size": 18234},
      {"path": "fe/src/pages/Login.tsx", "filename": "src/pages/Login.tsx", "language": "typescript", "size": 2341}
    ],
    "be": [
      {"path": "be/src/auth/auth.controller.ts", "filename": "src/auth/auth.controller.ts", "language": "typescript", "size": 3102}
    ]
  }
}
```

`filename` là đường dẫn tương đối trong thư mục role — dùng cho endpoint đọc file bên dưới. `language` là ngôn ngữ ghi trên code block lúc trích xuất (workflow chỉ còn trên disk thì suy từ đuôi file, vd. `md`, `tsx`).

### GET /workflow/{workflow_id}/artifacts/{role}/{path}

Đọc nội dung một file artifact cụ thể.

```bash
# Đọc nội dung file
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/a1b2c3d4.../artifacts/fe/src/pages/Login.tsx"

# Tải xuống dưới dạng binary
curl -O -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/a1b2c3d4.../artifacts/fe/src/pages/Login.tsx?download=1"

# Đọc toàn bộ markdown output của một agent
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/a1b2c3d4.../artifacts/be/_output.md"
```

### Hàng đợi workflow (`WORKFLOW_CONCURRENCY`)

- agent-api chạy tối đa `WORKFLOW_CONCURRENCY` workflow cùng lúc (mặc định `1` — nên giữ `1` vì Ollama chỉ có một slot và một model nạp sẵn; chạy song song chỉ làm model bị swap liên tục). Workflow gửi thêm nằm ở trạng thái `pending` trong hàng đợi **FIFO** và chạy lần lượt.
- `queue_position` (trong response của `POST /workflow/run` và `GET /workflow/{id}`): vị trí trong hàng đợi, đếm từ 1 (1 = chạy kế tiếp). Giá trị là `null` khi workflow không còn xếp hàng (sắp chạy, đang chạy hoặc đã kết thúc).
- `POST /agent/{role}` đi qua **cùng** hàng đợi (chiếm một slot như một workflow) — không còn chạy chen vào Ollama khi workflow đang chạy.
- Tối đa `WORKFLOW_MAX_QUEUE` (mặc định 20) run đang **chờ**; vượt → `429` cho cả `POST /workflow/run` lẫn `POST /agent/{role}`.
- Hủy workflow đang chờ hoặc đang chạy: [`POST /workflow/{workflow_id}/cancel`](#post-workflowworkflow_idcancel).
- Hàng đợi và cờ hủy chỉ nằm trong bộ nhớ: khi agent-api khởi động lại, workflow còn `pending`/`running` được xếp hàng lại và chạy tiếp (yêu cầu hủy đang chờ bị bỏ) — xem mục dưới. Với `WORKFLOW_RESUME_ON_RESTART=false` chúng chuyển sang `failed` (`"Bị gián đoạn do agent-api khởi động lại"`) như trước.

### Lưu trạng thái workflow (SQLite) và khôi phục sau restart

- agent-api lưu trạng thái mọi workflow vào SQLite tại `WORKFLOW_DB_PATH` (mặc định `/data/memory/workflows.sqlite3`, nằm trong volume `./data/memory` nên còn sau khi container restart hoặc được build lại). Mỗi bản ghi lưu dạng JSON đầy đủ, kèm cột index `workflow_id`, `status`, `created_at`. DB chạy WAL mode.
- Giữ tối đa **500** workflow mới nhất. Bản ghi đã kết thúc (`completed` / `failed` / `cancelled`) cũ nhất bị xóa trước; run đang `pending`/`running` không bao giờ bị xóa.
- Tiến trình được ghi lại sau mỗi agent hoàn thành, nên `GET /workflow/{id}` phản ánh tiến trình thật và vẫn đọc được sau restart.
- **Resume sau restart** (`WORKFLOW_RESUME_ON_RESTART=true`, mặc định): lúc startup, workflow còn `pending`/`running` được đưa lại vào hàng đợi (`status` về `pending`, `resume_attempts` + 1) và chạy tiếp — bước đã xong thành công được bỏ qua (không gọi LLM lại), bước đang dở và bước lỗi được chạy lại. Một run chỉ được tự chạy tiếp tối đa `WORKFLOW_MAX_RESUME_ATTEMPTS` lần (chống vòng lặp crash → restart), quá số lần → `failed` với lỗi `"Bị gián đoạn do agent-api khởi động lại — đã hết số lần tự chạy tiếp"`. Đặt `WORKFLOW_RESUME_ON_RESTART=false` để quay lại hành vi cũ (mọi run dở → `failed`, `"Bị gián đoạn do agent-api khởi động lại"`). Workflow đã kết thúc không bị thay đổi.
- Workflow cũ không có trong DB (chạy trước khi có SQLite, hoặc đã bị xóa do giới hạn 500) vẫn xem được nhờ dựng lại từ `data/artifacts` và `data/memory/episodic/workflow_runs.jsonl` (chỉ khôi phục được output của role có artifact). Run có artifact nhưng không có dòng hoàn tất trong JSONL được báo là `failed` (bị gián đoạn).
- Chỉ chạy agent-api với **1 process** (uvicorn 1 worker, như Dockerfile): bước khôi phục lúc startup coi mọi run đang chạy là của process cũ đã dừng.
- Nếu không mở được file SQLite (sai quyền, file hỏng) thì agent-api dừng ngay khi khởi động và ghi log lỗi. Sửa quyền (`sudo chown -R 10001:10001 data/memory data/artifacts` — container chạy bằng uid 10001) hoặc xóa file (mất lịch sử workflow trong DB; artifact trên disk vẫn còn) rồi khởi động lại.

```bash
# Xem nhanh DB (cần sqlite3 trên host)
sqlite3 data/memory/workflows.sqlite3 \
  "SELECT workflow_id, status, created_at FROM workflows ORDER BY created_at DESC LIMIT 10;"
```

### Giao diện theo dõi workflow (/ui)

**Trạng thái, hủy và kết nối:**

- **Token:** agent-api trả `401` → trang hiện hộp nhập `AGENT_API_TOKEN` (lấy bằng `sed -n 's/^AGENT_API_TOKEN=//p' .env.secrets`). Nút **🔑 Token** trên header để đổi hoặc xóa. Token chỉ lưu trong `sessionStorage` của tab (mất khi đóng tab), gửi qua header `Authorization`, không bao giờ nằm trên URL.
- **Poll nhẹ:** trang poll `GET /workflow/{id}/status` (ETag → `304` khi không đổi) và chỉ tải output đầy đủ khi cần.
- **Bước lỗi (✗ đỏ):** bước có output bắt đầu bằng `[LỖI …]` (hoặc nằm trong `failed_steps` khi chưa có output) hiện dấu ✗ đỏ trên sơ đồ 15 bước và trên tab; mở tab sẽ thấy thông báo "Bước này thất bại" ở đầu, chi tiết lỗi ngay bên dưới. Thanh trạng thái ghi thêm "· ✗ N lỗi" cạnh số bước. Workflow vẫn có thể "Completed" khi một vài bước lỗi.
- **Một số file không sinh được (⚠ vàng):** coding role sinh được một phần file — output có mục "⚠️ File generation errors" — hiện ⚠ trên tab và dấu ✓ màu vàng trên sơ đồ, kèm thông báo dẫn tới danh sách file lỗi. Các file còn lại vẫn dùng được.
- **Hàng đợi:** workflow đang chờ hiện "Đang chờ trong hàng đợi (vị trí N)" — vị trí 1 là chạy kế tiếp.
- **Hủy workflow:** nút "✕ Hủy workflow" hiện khi workflow `pending`/`running`. Sau khi xác nhận: run đang chờ bị hủy ngay; run đang chạy hiện "Đang hủy — sẽ dừng sau bước hiện tại" (bước đang chạy chạy nốt rồi dừng) và chuyển sang trạng thái **Cancelled** (badge xám). Workflow đã kết thúc thì không hủy được nữa.
- **Mất kết nối tạm thời:** khi agent-api khởi động lại hoặc mạng chập chờn (lỗi 5xx / không kết nối được), trang **không** xóa dữ liệu đang xem: hiện banner vàng "Mất kết nối tới agent-api…", tự thử lại sau 2.5s → 5s → 10s → 20s → tối đa 30s (hoặc bấm "Thử lại ngay"), banner tự ẩn khi kết nối lại. Chỉ khi workflow không tồn tại (404) trang mới dừng theo dõi và báo lỗi. Khi chuyển sang workflow khác, trang không bao giờ hiện dữ liệu của workflow trước trong lúc workflow mới chưa tải xong.
- **Tab ẩn:** khi tab trình duyệt bị ẩn, trang tạm dừng poll để đỡ tải agent-api; quay lại tab là cập nhật ngay.

**Điều hướng và hiển thị:**

- **Back/Forward:** URL `/ui?id=<workflow_id>` luôn khớp với workflow đang theo dõi. Mỗi lần mở một workflow khác thì có thêm một mục lịch sử; Back/Forward của trình duyệt chuyển qua lại giữa các workflow (workflow vừa rời đi sẽ ngừng poll). Back về `/ui` (không có `?id=`) thì quay lại màn hình trống. Bấm Track lại cùng ID hoặc tải lại trang không tạo mục lịch sử trùng.
- **Recent:** mục của hôm nay chỉ hiện giờ, mục của ngày khác hiện ngày + giờ. Di chuột lên mục để xem thời điểm đầy đủ. Workflow đang mở (`?id=` trên URL) có viền nổi bật.
- **Dùng bằng bàn phím:** mục Recent, các bước trên sơ đồ 15 bước, tab và tên file artifact đều là nút thật — dùng `Tab` / `Shift+Tab` để di chuyển, `Enter` hoặc `Space` để mở (viền focus màu tím chỉ hiện khi dùng bàn phím). Đóng trình xem file bằng nút ✕ từ bàn phím thì focus quay về tên file vừa mở, không nhảy lên đầu trang. Trình đọc màn hình đọc được tên và trạng thái từng bước (vd. "Bước 4/15: TA — Technical Architecture (đang chạy)"), bước đang chạy được đánh dấu là bước hiện tại. Khi hệ điều hành bật giảm chuyển động (prefers-reduced-motion), các hiệu ứng nhấp nháy/xoay/chuyển cảnh được tắt.
- **Download All:** file zip của một role được tạo ngay trên trình duyệt; liên kết tạm của file được giữ khoảng 10 giây sau khi bấm tải rồi mới thu hồi, để trình duyệt kịp lưu file kể cả khi zip lớn.
- **Copy ID / Copy code chạy cả trên http thường:** Clipboard API của trình duyệt chỉ có trong secure context (https hoặc localhost). Khi mở UI qua `http://<ip>:8091`, UI tự chuyển sang cách sao chép cũ (`document.execCommand('copy')`). Mọi phản hồi (sao chép, hủy workflow, tải zip) hiện dưới dạng toast ở góc dưới phải, trình đọc màn hình cũng đọc được. Nếu không sao chép được, toast hiện luôn Workflow ID để chép tay.
- **Bảng và output dài:** ô bảng tự xuống dòng (cột đầu chỉ giữ một dòng khi mọi ô của cột đều ngắn). Bảng chỉ cuộn ngang trong khung riêng khi có quá nhiều cột, bảng cao cuộn dọc với hàng tiêu đề dính trên. Thanh tab các bước dính ngay dưới header khi cuộn output dài. Bước đang chạy tự được cuộn vào khung của dải tiến trình. Trên điện thoại, thanh trạng thái thu gọn và vẫn có nút hủy.
- **Khối code:** chỉ khối có ghi ngôn ngữ mà highlight.js hỗ trợ mới được tô màu; khối không ghi ngôn ngữ (sơ đồ ASCII, cây thư mục, log) không bao giờ bị tô. Việc tô màu chỉ chạy khi khối sắp hiện trên màn hình. Một số tên ngôn ngữ được đổi trước khi tô (bảng `HL_ALIASES` trong `workflow.html`): `tf`/`hcl`/`terraform`/`mermaid`/`text` → không tô; `conf` → nginx; `Dockerfile` → dockerfile; `Jenkinsfile`/`gradle` → groovy; `env` → ini; `shell`/`zsh` → bash. Mỗi khối code (và trình xem file artifact) có nút **Copy**.

**Chạy offline — thư viện giao diện đi kèm repo:**

Giao diện `/ui` không tải gì từ Internet/CDN. Các thư viện JS/CSS nằm sẵn trong `agent-api/static/vendor/`, được phục vụ qua `/ui/static/vendor/<file>`. Phiên bản ghi ngay trong tên file, mỗi thư viện kèm file LICENSE:

| Thư viện | File | Vai trò |
|---|---|---|
| marked 11.2.0 | `marked-11.2.0.min.js` | Render markdown |
| DOMPurify 3.4.17 | `dompurify-3.4.17.min.js` | Lọc HTML (giấy phép Apache-2.0 hoặc MPL-2.0) |
| highlight.js 11.12.0 (gói `@highlightjs/cdn-assets`) | `highlight-11.12.0.min.js` + `highlight-11.12.0-github-dark.min.css` | Tô màu code |
| highlight.js grammar lẻ | `highlight-11.12.0-<ngôn ngữ>.min.js`: dockerfile, nginx, dart, groovy, properties | Lấy nguyên bản từ `npm pack @highlightjs/cdn-assets@11.12.0`, dùng chung `highlight-11.12.0.LICENSE`, phải nạp **sau** `highlight-11.12.0.min.js` |
| JSZip 3.10.2 | `jszip-3.10.2.min.js` | Chỉ nạp khi bấm "Download All" lần đầu |

Nếu marked/DOMPurify không tải được (file thiếu hoặc bị chặn), trang vẫn poll bình thường và hiện output của từng bước dạng văn bản thô đã escape, kèm dòng cảnh báo "Không định dạng được markdown".

Nâng cấp một thư viện:
1. `npm pack <gói>@<phiên bản>`, giải nén, chép đúng file `.min.js`/`.css` và LICENSE vào `agent-api/static/vendor/`, đổi tên thành `<lib>-<x.y.z>…`
2. Sửa đường dẫn `/ui/static/vendor/...` trong `workflow.html`
3. Xóa file `.js`/`.css` của bản cũ
4. Chạy `python -m pytest tests/test_workflow_ui.py`. Test kiểm tra: không còn CDN, mọi file được tham chiếu đều tồn tại, banner khớp phiên bản trong tên file, có LICENSE, không sót file `.js`/`.css` cũ.

Thêm ngôn ngữ cho highlight.js: chép `languages/<lang>.min.js` cùng phiên bản theo đúng quy tắc đặt tên `highlight-11.12.0-<lang>.min.js`, rồi thêm thẻ `<script>` sau `highlight-11.12.0.min.js` (test kiểm tra tên file, LICENSE, banner phiên bản và việc file được dùng).

---

## 9. RAG API — tài liệu đầy đủ

**Base URL:** `http://localhost:8090`

**Xác thực:** mọi route trừ `GET /health` cần header `Authorization: Bearer $RAG_API_TOKEN` (token trong `.env.secrets`, nạp bằng `set -a; . ./.env.secrets; set +a` — xem [Xác thực API bằng token](#xác-thực-api-bằng-token)). Thiếu/sai token → **401**; `RAG_API_TOKEN` rỗng thì rag-api tắt xác thực (`auth_enabled: false` trong `/health`). Mỗi response có header `X-Request-ID` (uuid4, hoặc giá trị `X-Request-ID` hợp lệ client gửi lên); lỗi **500** không lộ chi tiết — body chỉ có `{"detail": "...", "request_id": "..."}`, tra log rag-api theo `request_id`.

### GET /health

Không cần token. Mặc định **rẻ** (không gọi dịch vụ ngoài) — dùng cho Docker healthcheck. `?deep=true` kiểm tra thêm Qdrant (`/readyz`), Ollama (`/api/tags` + `EMBEDDING_MODEL` đã pull) và Neo4j (khi bật) với timeout ngắn; có mục chưa sẵn sàng → **HTTP 503**, `status: "unavailable"`.

```bash
curl -s http://localhost:8090/health | jq
curl -s "http://localhost:8090/health?deep=true" | jq   # thêm "checks": {qdrant, ollama, neo4j}
```

```json
{
  "status": "ok",
  "ollama_base_url": "http://ollama:11434",
  "qdrant_url": "http://qdrant:6333",
  "collection_prefix": "yan_raw_docs",
  "embedding_model": "qwen3-embedding:8b",
  "chat_model": "qwen3.6:35b",
  "rag_top_k": 5,
  "ollama_request_timeout": 1200.0,
  "auth_enabled": true,
  "reranker_enabled": false,
  "graph": {
    "enabled": true,
    "neo4j_uri": "bolt://neo4j:7687",
    "entity_extraction": false
  }
}
```

`ollama_request_timeout`: timeout (giây) mỗi lần gọi `CHAT_MODEL` — dùng để căn Valve `timeout` của tool [`yan_knowledge_base`](#tool-1-yan_knowledge_basepy--hỏi-đáp-tài-liệu-nội-bộ) (phải lớn hơn giá trị này). `auth_enabled`: `RAG_API_TOKEN` có được đặt hay không; `reranker_enabled`: `RERANKER_URL` có được đặt hay không. Với `?deep=true` response có thêm `checks` (mỗi mục `{"ok": bool, "error"?: ...}`; `ollama` có `embedding_model_pulled`) và `graph.neo4j_connected` — trường này **chỉ** có ở chế độ deep.

### GET /metrics

Prometheus metrics (cần token): latency theo endpoint (`rag_http_request_duration_seconds`), số hit truy hồi (`rag_retrieve_hits`), latency embed/rerank (`rag_embed_duration_seconds`, `rag_rerank_duration_seconds`), lỗi rerank (`rag_rerank_failures_total`), chunk/batch/lỗi ingest (`rag_ingest_chunks_total`, `rag_ingest_batches_total`, `rag_ingest_failures_total`).

```bash
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/metrics | grep '^rag_'
```

### GET /projects

Liệt kê tất cả project và trạng thái index.

```bash
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/projects | jq
```

```json
{
  "raw_data_dir": "/data/raw",
  "projects": {
    "myproject": {
      "collection": "yan_raw_docs__myproject",
      "indexed": true,
      "points_count": 287
    },
    "marketplace": {
      "collection": "yan_raw_docs__marketplace",
      "indexed": false,
      "points_count": null
    }
  }
}
```

### POST /ingest

Ingest tài liệu vào Qdrant (+ Neo4j nếu `GRAPH_ENABLED=true`).

**Ingest tăng dần:** `point_id` tất định theo (`relative_path`, `loader_index`, `chunk_index`, `content_hash`, `embedding_model`). Ingest không-reset chỉ embed + upsert chunk **mới/đã sửa**; chunk không đổi được bỏ qua (`skipped_unchanged`) — chạy lại khi không có gì đổi thì không gọi Ollama lần nào. Chunk của file đã sửa/xóa/đổi tên bị dọn khỏi Qdrant và Neo4j (`stale_removed`). Không còn lời gọi embed "health check": vector size đọc từ collection có sẵn, hoặc lấy từ batch embed thật đầu tiên.

> Payload của chunk không đổi **không** được ghi lại (doc_type/module suy luận, `created_at` giữ giá trị lần embed đầu). Sau khi đổi luật suy luận metadata hoặc `RAW_DATA_DIR`, chạy `/reset-ingest` để làm mới.
>
> Trích xuất thực thể (`GRAPH_ENTITY_EXTRACTION`) cũng chỉ chạy cho chunk **mới** trong Neo4j: bật `GRAPH_ENTITY_EXTRACTION` sau lần ingest đầu, hoặc muốn thử lại sau một lần trích xuất không ra thực thể nào → chạy `/reset-ingest`.

**Request body:**

| Trường | Mô tả |
|---|---|
| `project` | Chỉ ingest một project cụ thể. Bỏ trống để ingest tất cả. |
| `reset` | `true` = embed lại toàn bộ theo kiểu **blue/green** (xem [`/reset-ingest`](#post-reset-ingest)): index cũ chỉ được thay khi **mọi** batch thành công, nếu không thì giữ nguyên (`reset_applied: false`). |
| `background` | `true` = chạy nền: trả ngay **HTTP 202** `{"job_id", "status": "queued", "status_url": "/ingest/jobs/{job_id}"}`, theo dõi bằng [`GET /ingest/jobs/{job_id}`](#get-ingestjobsjob_id). Mặc định `false` (đồng bộ như trước). |

**Khóa theo project:** hai lần ingest **cùng** project không chạy song song — lần sau nhận **HTTP 409** (không xếp hàng chờ). Ingest tất cả project bỏ qua project đang bận (`status: "busy"` trong `details`, tên nằm trong `projects_busy`). Job nền chạy lần lượt (một worker); quá nhiều job đang chờ/chạy → **HTTP 429**.

**Định dạng collection:** collection mới có named dense vector `dense` (cosine) + sparse vector `sparse` (modifier IDF) và payload index keyword cho `module`, `project`, `doc_type` (lọc nhanh khi truy vấn). Collection tạo trước bản này (một vector dense không tên) vẫn dùng được — ingest không-reset ghi tiếp đúng định dạng cũ, truy vấn chỉ-dense kèm cảnh báo trong log — response báo `index_format: "legacy"`; chạy `/reset-ingest` một lần để chuyển sang `"hybrid"`.

```bash
# Ingest tất cả projects
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" -X POST http://localhost:8090/ingest | jq

# Ingest một project cụ thể
curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject"}' | jq

# Reset và ingest lại một project
curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject", "reset": true}' | jq

# Chạy nền (202 + job_id) rồi theo dõi
JOB=$(curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject", "background": true}' | jq -r .job_id)
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/ingest/jobs/$JOB | jq
```

**Response — ingest một project** (trả về phẳng):

```json
{
  "project": "myproject",
  "collection": "yan_raw_docs__myproject",
  "status": "ok",
  "documents": 24,
  "chunks": 287,
  "upserted": 3,
  "skipped_unchanged": 284,
  "failed_batches": 0,
  "batch_error": null,
  "points_count": 287,
  "graph_chunks_saved": 12,
  "stale_removed": 2,
  "idempotent": true,
  "reset": false,
  "index_format": "hybrid"
}
```

Khi `reset: true`, response có thêm `reset_applied` (`false` = reset bị hủy vì có batch lỗi, index cũ giữ nguyên — kèm `message`).

**Response — ingest tất cả project:** `status`, `projects_ingested`, `projects_busy`, `total_documents`, `total_chunks`, `total_upserted`, `total_skipped_unchanged`, `reset` và `details.{project}` (mỗi project có đúng các trường như trên).

| Trường (mỗi project) | Mô tả |
|---|---|
| `documents` / `chunks` | Số tài liệu đọc được / số chunk sau khi chia |
| `upserted` | Số chunk vừa embed + upsert ở lần này (bằng 0 khi không có gì đổi) |
| `skipped_unchanged` | Số chunk đã có sẵn trong Qdrant, không embed lại |
| `stale_removed` | Số point cũ (chunk của file đã sửa/xóa) đã xóa |
| `failed_batches` / `batch_error` | Số batch embed lỗi (đã bỏ qua sau `INGEST_EMBED_RETRIES` lần thử) và lỗi đầu tiên, ví dụ Ollama không phản hồi hoặc lệch dimension ("Chạy POST /reset-ingest") |
| `points_count` | Số point trong collection |
| `index_format` | `hybrid` (dense + sparse) hoặc `legacy` (collection cũ chỉ dense — cần `/reset-ingest`) |
| `reset_applied` | Chỉ khi `reset: true`: index mới đã được thay vào (alias đã trỏ sang) hay chưa |
| `graph_chunks_saved` | Số Chunk ghi vào Neo4j ở lần này (bằng 0 khi không có gì đổi; file có chunk mới thì cả các chunk không đổi của file đó cũng được ghi lại để giữ chuỗi `NEXT_CHUNK`) |

Project không có file hỗ trợ trả `"status": "empty"`.

### GET /ingest/jobs/{job_id}

Trạng thái job nền (tạo bằng `"background": true` ở `/ingest` hoặc `/reset-ingest`): `queued` | `running` | `succeeded` | `failed`.

```json
{
  "job_id": "3f2a...",
  "project": "myproject",
  "reset": false,
  "status": "succeeded",
  "created_at": "2026-05-12T03:00:00+00:00",
  "started_at": "2026-05-12T03:00:00+00:00",
  "finished_at": "2026-05-12T03:02:41+00:00",
  "result": { "project": "myproject", "status": "ok", "upserted": 3, "...": "..." },
  "error": null
}
```

`result` có đúng dạng response ingest đồng bộ. Registry nằm trong bộ nhớ (giữ tối đa 100 job gần nhất) — rag-api restart thì job cũ mất → **404**.

### POST /reset-ingest

Embed lại toàn bộ (tương đương `POST /ingest` với `"reset": true`) — cho tất cả project, hoặc một project nếu truyền `project`; nhận cả `"background": true`. Cơ chế **blue/green**: dữ liệu được embed vào một collection vật lý **mới** `{collection}__v{unix_ms}`; chỉ khi **mọi** batch thành công thì alias Qdrant `{collection}` mới được trỏ sang (thao tác alias nguyên tử) rồi collection cũ mới bị xóa. Reset lỗi (Ollama down, `EMBEDDING_MODEL` chưa pull, một batch lỗi...) → index cũ **giữ nguyên**, collection mới bị xóa, response có `reset_applied: false` + `failed_batches` / `batch_error`. Graph Neo4j của project theo cùng quy tắc: chỉ bị xóa rồi dựng lại khi index đã thay (`reset_applied: true`). Truy vấn luôn dùng tên alias `{collection}`; collection thật cùng tên tạo trước bản blue/green bị xóa ngay trước khi tạo alias (cửa sổ trống chỉ vài ms).

> **Nâng cấp — chạy một lần:** sau khi nâng cấp lên bản có hybrid search, chạy `/reset-ingest` **một lần cho mỗi project** để bật hybrid (dense + sparse) và chunking mới. Trước đó collection cũ vẫn trả lời bình thường nhưng chỉ dùng dense (`index_format: "legacy"`, log rag-api có cảnh báo `định dạng CŨ`).

```bash
# Reset và ingest lại toàn bộ
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" -X POST http://localhost:8090/reset-ingest | jq

# Reset một project cụ thể
curl -s -X POST http://localhost:8090/reset-ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject"}' | jq
```

### POST /ask

Hỏi đáp RAG: embed câu hỏi (kèm instruction Qwen3 — `EMBED_QUERY_INSTRUCTION`) → tìm kiếm **hybrid** dense + sparse trong Qdrant, gộp bằng RRF (collection cũ: chỉ dense) → ngưỡng `RAG_SCORE_THRESHOLD` → rerank tùy chọn (`RERANKER_URL`; lỗi → giữ thứ tự fused) + `RERANK_SCORE_THRESHOLD` → cắt `top_k` → Neo4j enrichment (lọc cùng project/module) → sinh câu trả lời bằng LLM. Context đưa LLM nằm trong `<context>...</context>`, mỗi nguồn là khối `[n]`; LLM được yêu cầu trích dẫn `[n]` sau mỗi ý.

**Mã lỗi:** 400 tên project sai quy tắc · 401 thiếu/sai token · 404 project chưa được ingest · 409 collection được index bằng `EMBEDDING_MODEL` khác dimension (chạy `/reset-ingest`) · 503 GPU hết VRAM khi embed câu hỏi · 500 lỗi nội bộ (body có `request_id`).

**Request body:**

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `question` | string | ✅ | Câu hỏi |
| `project` | string\|null | | Lọc theo project (null = search tất cả) |
| `module` | string\|null | | Lọc theo module trong project |
| `top_k` | int\|null | | Số chunk trả về (null = dùng env `RAG_TOP_K`) |

```bash
# Query toàn bộ (tất cả collections)
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Mô tả auth flow?"}' | jq

# Query theo project
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Schema billing như thế nào?", "project": "myproject"}' | jq

# Query theo project + module (chính xác nhất)
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "JWT refresh token flow?", "project": "myproject", "module": "auth"}' | jq

# Tùy chỉnh số chunk trả về
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Kiến trúc marketplace?", "project": "myproject", "top_k": 10}' | jq

# Chỉ lấy phần câu trả lời
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Database schema là gì?", "project": "myproject", "module": "billing"}' \
  | jq .answer
```

**Response:**

```json
{
  "answer": "Schema billing bao gồm bảng invoices [1]...",
  "sources": [
    {
      "score": 0.0328,
      "score_type": "rrf",
      "ref": 1,
      "project": "myproject",
      "module": "billing",
      "doc_type": "schema",
      "chunk_type": "table",
      "source_file": "billing-schema.md",
      "source_path": "/data/raw/myproject/billing/billing-schema.md",
      "relative_path": "myproject/billing/billing-schema.md",
      "file_type": "md",
      "chunk_index": 3,
      "section": "myproject/billing/billing-schema.md › Billing › Bảng invoices",
      "page_start": null,
      "page_end": null,
      "preview": "| Field | Type | Description |..."
    }
  ],
  "citations": [1],
  "invalid_citations": []
}
```

`citations`: các số `[n]` hợp lệ mà câu trả lời đã trích (theo thứ tự xuất hiện, khớp `sources[].ref`). `invalid_citations`: số `[n]` không tồn tại trong context — đã bị loại khỏi `answer`, cuối câu trả lời có ghi chú "Đã loại trích dẫn không tồn tại...".

**Metadata của `sources[]`:**

| Trường | Mô tả |
|---|---|
| `score` | Điểm của nguồn — ý nghĩa tùy `score_type` |
| `score_type` | `dense` (cosine 0–1, collection cũ) · `rrf` (điểm hybrid đã gộp RRF) · `rerank` (điểm của reranker) · `graph` (số thực thể khớp — **không** so sánh được với điểm khác) |
| `ref` | Số thứ tự `[n]` của nguồn trong context (`citations` trỏ tới số này) |
| `project` | Tên project |
| `module` | Tên module (thư mục con) |
| `doc_type` | Loại tài liệu: `prd`, `schema`, `api`, `architecture`, `spec`, `other` |
| `chunk_type` | Loại chunk: `paragraph`, `table`, `code`, `heading` |
| `source_file` | Tên file gốc |
| `source_path` | Đường dẫn file trong container rag-api |
| `relative_path` | Đường dẫn tương đối trong `data/raw/` |
| `chunk_index` | Số thứ tự chunk trong file |
| `section` | Breadcrumb `relative_path › H1 › H2` (Markdown); file khác chỉ có phần `relative_path` |
| `page_start` / `page_end` | Trang PDF (đánh số từ 1) mà chunk bao phủ; `null` với file không phải PDF |
| `preview` | 500 ký tự đầu của chunk |

### POST /retrieve

Chỉ truy hồi (embed → Qdrant → Neo4j), **không** gọi `CHAT_MODEL`. Body giống `/ask`.
Trả về `context` (chunk nguyên văn theo định dạng `[SOURCE n]` / `[GRAPH CONTEXT n]`,
đúng chuỗi mà `/ask` đưa cho LLM) và `sources` (cùng các trường như `/ask`, gồm `score_type`,
`ref`, `section`, `page_start`/`page_end`). agent-api dùng endpoint này cho mọi
node workflow nên không phải swap sang `CHAT_MODEL` ở mỗi bước; timeout phía agent-api là
`RAG_RETRIEVE_TIMEOUT` (mặc định 30 giây). Đo chất lượng truy hồi (recall@k, MRR) bằng
[`eval/`](eval/README.md).

```bash
curl -s -X POST http://localhost:8090/retrieve \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "JWT refresh token flow?", "project": "myproject", "top_k": 4}' | jq -r .context
```

> Tên `project` (mọi endpoint) phải là một tên thư mục đơn giản trong `data/raw/`: chữ, số,
> `_`, `.`, `-`, ký tự đầu là chữ/số. Tên sai quy tắc (`.`, `..`, `/`, `a/b`...) → HTTP 400.

### Qdrant — kiểm tra trực tiếp

```bash
# Liệt kê tất cả collections
curl -s http://localhost:6333/collections | jq

# Chi tiết một collection
curl -s http://localhost:6333/collections/yan_raw_docs__myproject | jq

# Đếm số points trong collection
curl -s -X POST http://localhost:6333/collections/yan_raw_docs__myproject/points/count \
  -H "Content-Type: application/json" \
  -d '{"exact": true}' | jq

# Xóa collection thủ công
curl -s -X DELETE http://localhost:6333/collections/yan_raw_docs__myproject | jq
```

### Ollama — kiểm tra trực tiếp

```bash
# Danh sách model đã pull
curl -s http://localhost:11434/api/tags | jq .models[].name

# Kiểm tra Ollama đang hoạt động
curl -s http://localhost:11434/

# Chat trực tiếp (không qua RAG)
curl -s -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6:35b",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }' | jq .message.content
```

---

## 10. Artifact System

Sau khi mỗi coding agent hoàn thành, output markdown được tự động quét để trích xuất file code và lưu vào disk.

**Roles có artifact:** `fe`, `mobile`, `be`, `dba`, `da`, `tech_lead`, `devsecops` (field `extract_artifacts` trong [role registry](#role-registry--cấu-hình-hành-vi-theo-role))

**Layout thư mục artifact:**

```
/data/artifacts/{workflow_id}/{role}/
├── _output.md              ← Toàn bộ markdown output của agent (luôn có, ghi đầu tiên)
├── src/pages/Login.tsx     ← File được trích xuất từ ### FILE: directive
├── src/hooks/useAuth.ts
├── schema.sql
└── Dockerfile
```

Mỗi lần trích xuất artifact của một role (lần chạy đầu hoặc khi Clarifier re-gen role đó), thư mục `/data/artifacts/{workflow_id}/{role}/` được **dọn sạch trước khi ghi**: file của lần sinh trước mà lần này không còn sinh ra sẽ không còn trong danh sách artifact. Việc xóa chỉ diễn ra bên trong đúng thư mục role — không theo symlink, và từ chối nếu thư mục role nằm ngoài `ARTIFACT_DIR/<workflow>/<role>`.

File mà coding agent **không sinh được** (timeout, lỗi Ollama, nội dung rỗng…) không được lưu thành artifact — xem section `## ⚠️ File generation errors` trong `_output.md` của role ([Cơ chế sinh code](#cơ-chế-sinh-code-artifact-roles)).

**Cơ chế nhận diện file trong markdown:**

| Ưu tiên | Pattern nhận diện | Ví dụ |
|---|---|---|
| 1 (cao nhất) | `### FILE: path/to/file.ext` + code block ngay sau. Đường dẫn bọc backtick hoặc in đậm được bóc trang trí (`` ### FILE: `src/a.ts` ``, `### FILE: **src/a.ts**` → lưu `src/a.ts`) | `### FILE: src/auth/login.tsx` |
| 2 | Dòng comment đầu code block | `// filename: src/Login.tsx` |
| 3 | Bold/heading ngay trước code block | `**src/Login.tsx**` |
| 4 (fallback) | Đặt tên theo ngôn ngữ (6 ký tự đầu) + index. Dockerfile: block đầu là `Dockerfile`, các block sau `Dockerfile.02`, `Dockerfile.03`… (`docker build -f Dockerfile.02 .`). Tên tự động không bao giờ trùng file đã lưu | `yaml-01.yml`, `python-02.py`, `typesc-03.ts` |

**Chống lặp output của model nhỏ:** khi một dòng lặp quá 8 lần liên tiếp, phần lặp bị cắt và chèn một dòng marker `... (repeated pattern truncated)` viết bằng comment đúng cú pháp của file: `//` (TS/JS/Java/Go...), `#` (Python/YAML/shell/Dockerfile), `--` (SQL), `/* */` (CSS), `<!-- -->` (Markdown/HTML/XML). File JSON và định dạng không rõ cú pháp comment chỉ bị cắt, không chèn marker, nên file vẫn hợp lệ.

**Truy cập artifacts qua API:**

```bash
# Liệt kê tất cả artifacts của workflow
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://localhost:8091/workflow/{id}/artifacts | jq

# Đọc nội dung file
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/{id}/artifacts/fe/src/pages/Login.tsx"

# Tải xuống binary
curl -O -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/{id}/artifacts/be/src/auth/auth.service.ts?download=1"

# Đọc raw output markdown của agent
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" "http://localhost:8091/workflow/{id}/artifacts/be/_output.md"
```

---

## 11. Clarifier Regen Loop

### Cơ chế hoạt động

1. **Workflow hoàn thành** → Clarifier agent sinh §10 "Recommended Re-generation List"
2. **Parse danh sách** → `_parse_clarifier_regen_list()` quét bảng §10, tìm tên role trong cột "Agent Role"
3. **Re-run từng agent** → mỗi role trong danh sách được chạy lại qua `run_single_step()` với `prev_outputs` đầy đủ nhất (bao gồm output mới của các agent đã re-gen trước đó trong cùng loop)
4. **Re-run Clarifier** → Clarifier được chạy lại với outputs đã cập nhật để đánh giá lại
5. **Lặp** → nếu Clarifier mới vẫn đề xuất re-gen → lặp tiếp, tối đa `CLARIFIER_REGEN_LOOPS` lần

### Roles có thể được re-gen

`fe`, `mobile`, `dba`, `be`, `da`, `tech_lead`, `devsecops` (field `regen_eligible` trong [role registry](#role-registry--cấu-hình-hành-vi-theo-role)). Role re-gen **thành công** thì thư mục artifact của role đó được dọn sạch và trích xuất lại (và role được gỡ khỏi `failed_steps` / `error` nếu lần đầu lỗi); re-gen lỗi (exception hoặc output `[LỖI trong <role>]`) giữ nguyên output và artifact cũ.

Các planning roles (`ba`, `pm`, `sa`, `ta`, `designer`, `tl`, `tester`) không nằm trong danh sách eligible để tránh thay đổi foundation của toàn pipeline.

### Cấu hình

```env
CLARIFIER_REGEN_LOOPS=1   # số vòng lặp tối đa
CLARIFIER_REGEN_LOOPS=0   # tắt hoàn toàn tính năng
CLARIFIER_REGEN_LOOPS=2   # tăng nếu muốn nhiều vòng tinh chỉnh hơn
```

### Theo dõi qua log

```bash
docker compose logs -f agent-api | grep "Clarifier regen"
```

Output mẫu:
```
Clarifier regen loop 1/1: re-generating roles=['be', 'dba']
Clarifier regen loop 1: be re-generated (15432 chars)
Clarifier regen loop 1: dba re-generated (8921 chars)
Clarifier regen loop 1: clarifier re-run xong (12340 chars)
```

---

## 12. Episodic Memory Logging

Mỗi lần workflow kết thúc (`completed`, `failed` hoặc `cancelled` — đúng một dòng mỗi run), agent-api tự động ghi log vào file dưới đây. Run bị gián đoạn do agent-api khởi động lại được tự chạy tiếp (`WORKFLOW_RESUME_ON_RESTART`) và ghi log khi lần chạy tiếp kết thúc. Ngoại lệ: run bị chuyển sang `failed` ngay lúc startup (tắt resume, hết `WORKFLOW_MAX_RESUME_ATTEMPTS`, hoặc bản ghi hỏng) **không** có dòng log — xem trạng thái của chúng qua `GET /workflow/{id}` hoặc `GET /workflows`.

```
data/memory/episodic/workflow_runs.jsonl
```

**Xoay vòng:** khi file đạt `WORKFLOW_RUNS_LOG_MAX_BYTES` (mặc định 5 MiB; `0` = không xoay vòng), nó được đổi tên thành `workflow_runs.jsonl.1` (bản cũ hơn lùi thành `.2` … `.N`, giữ `WORKFLOW_RUNS_LOG_BACKUPS` bản, mặc định 3; `0` = xóa luôn thay vì giữ bản sao). Truy vấn toàn bộ lịch sử thì đọc cả các file `.1..N` (vd. `cat data/memory/episodic/workflow_runs.jsonl* | jq ...`).

Mỗi dòng là một JSON object:

```json
{
  "workflow_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "project": "myproject",
  "user_input": "Xây dựng hệ thống thanh toán...",
  "completed_steps": ["ba","pm","sa","ta","designer","tl","fe","mobile","dba","be","da","tech_lead","tester","devsecops","clarifier"],
  "steps_count": 15,
  "status": "completed",
  "error": null,
  "duration_seconds": 1842.5,
  "timestamp": "2026-06-06T10:30:00+00:00"
}
```

**Truy vấn log:**

```bash
# Xem 10 workflow gần nhất
tail -n 10 data/memory/episodic/workflow_runs.jsonl | jq .

# Lọc workflow thất bại
cat data/memory/episodic/workflow_runs.jsonl | jq 'select(.status == "failed")'

# Thống kê thời gian trung bình (giây)
cat data/memory/episodic/workflow_runs.jsonl | jq '[.duration_seconds] | add/length'

# Lọc theo project
cat data/memory/episodic/workflow_runs.jsonl | jq 'select(.project == "myproject")'

# Workflow nào chạy không đủ 15 bước
cat data/memory/episodic/workflow_runs.jsonl | jq 'select(.steps_count < 15)'
```

---

## 13. Open WebUI — Custom Tools

### Cài đặt

1. Mở [http://localhost:8085](http://localhost:8085)
2. **Admin Panel → Tools → "+" (Add Tool)**
3. Dán nội dung file tool, nhấn **Save**
4. Bật tool trong **Model Settings → Tools** cho model đang dùng

> **Cập nhật tool:** tool được dán tay vào Admin Panel nên **không** tự cập nhật khi pull code mới — dán lại cả hai file (hiện là `yan_knowledge_base` **1.3.0** và `yan_agent_workflow` **2.2.0**), rồi điền Valve token mới (`rag_api_token`, `agent_api_token`). Giá trị Valve đã lưu từ bản cũ (vd. `timeout` 120, URL `localhost` / `host.docker.internal`) giữ nguyên tới khi sửa tay trong **Valves**.
>
> **URL theo tên service:** Valve URL mặc định là tên service trong compose (`http://rag-api:8090`, `http://agent-api:8091`) — đúng khi Open WebUI chạy cùng network `yan` của stack. `localhost` / `host.docker.internal` **không** dùng được từ trong container vì cổng host chỉ bind `127.0.0.1`. Open WebUI chạy ở container/compose khác thì nối vào network của stack rồi giữ nguyên URL theo tên service:
> ```bash
> docker network connect rag-agent-platform_yan <container>
> ```

### Tool 1: `yan_knowledge_base.py` — Hỏi đáp tài liệu nội bộ

**Mục đích:** Query RAG API từ giao diện chat Open WebUI — tìm thông tin trong PRD, spec, architecture docs đã ingest.

**Valves (cấu hình):**

| Valve | Mặc định | Mô tả |
|---|---|---|
| `rag_api_url` | `http://rag-api:8090` | URL rag-api — tên service trong compose. `localhost` / `host.docker.internal` không dùng được từ trong container vì cổng host chỉ bind `127.0.0.1` |
| `rag_api_token` | `""` | Bearer token của rag-api (= `RAG_API_TOKEN` trong `.env.secrets`; lấy bằng `sed -n 's/^RAG_API_TOKEN=//p' .env.secrets`). Để trống chỉ khi rag-api tắt xác thực; trống/sai khi rag-api bật xác thực → tool báo HTTP 401 |
| `timeout` | `1260` | Timeout chờ `/ask` (giây). Phải ≥ `OLLAMA_REQUEST_TIMEOUT` của rag-api (1200 trong `.env`; xem `curl -s localhost:8090/health \| jq .ollama_request_timeout`) + thời gian embed/truy hồi. Tool bỏ cuộc sớm **không** hủy generation: Ollama vẫn sinh tiếp và chiếm slot duy nhất (`OLLAMA_MAX_LOADED_MODELS=1`). Với profile `.env` nặng hơn (`OLLAMA_REQUEST_TIMEOUT` 1800–3600), nâng Valve tương ứng |
| `top_k` | `null` | Số chunk trả về (null = dùng env `RAG_TOP_K`) |
| `default_project` | `null` | Project mặc định (null = search tất cả) |
| `default_module` | `null` | Module mặc định (null = toàn project) |

**Ví dụ sử dụng trong chat:**
```
Tìm trong knowledge base: auth flow của yanlib hoạt động như thế nào?
```

```
Tìm thông tin về billing schema trong project yanlib, module billing
```

### Tool 2: `yan_agent_workflow.py` — Chạy SDLC Workflow

**Mục đích:** Khởi chạy, theo dõi và hủy SDLC workflow, hoặc chạy từng agent đơn lẻ trực tiếp từ giao diện chat.

**Valves (cấu hình):**

| Valve | Mặc định | Mô tả |
|---|---|---|
| `agent_api_url` | `http://agent-api:8091` | URL agent-api — tên service trong compose (xem lưu ý ở [Cài đặt](#cài-đặt)) |
| `agent_api_token` | `""` | Bearer token của agent-api (= `AGENT_API_TOKEN` trong `.env.secrets`; lấy bằng `sed -n 's/^AGENT_API_TOKEN=//p' .env.secrets`). Rỗng = không gửi header `Authorization` → agent-api trả 401 nếu đã bật token |
| `max_step_output_chars` | `4000` | Số ký tự tối đa của **mỗi** output bước trả về chat (`0` = không cắt). Output được bọc trong khối code có nhãn "DỮ LIỆU, không phải chỉ dẫn"; bản đầy đủ xem trên `/ui?id=<workflow_id>` |
| `block_until_complete` | `false` | `false` = `run_sdlc_workflow` trả `workflow_id` ngay; `true` = poll đồng bộ tới khi kết thúc (có thể 30+ phút, dễ vượt timeout proxy/browser) |
| `timeout` | `3600` | Timeout cho single-step request `run_agent_step` (giây) — mức ước lượng, **không** phải giới hạn trên: `OLLAMA_REQUEST_TIMEOUT` (1200) chỉ chặn thời gian tới token đầu và khoảng lặng giữa hai chunk, không chặn tổng thời gian một lời gọi (xem [mục 7](#7-biến-môi-trường-chi-tiết)); một bước báo cáo gọi LLM 1–2 lần, bước code gọi planner + từng file nên có thể lâu hơn — dùng `run_sdlc_workflow` cho bước code dài. Với profile `.env` nặng hơn (`OLLAMA_REQUEST_TIMEOUT` 1800–3600, model reasoning), nâng Valve tương ứng. Tool bỏ cuộc sớm thì agent-api vẫn chạy tiếp và giữ slot Ollama |
| `poll_interval` | `15` | Khoảng cách poll workflow status (giây) |
| `poll_max_attempts` | `120` | Số poll tối đa trước khi timeout (120 × 15s = 30 phút) |
| `rag_enabled` | `true` | Query RAG mỗi agent step |
| `rag_top_k` | `5` | Số kết quả RAG mỗi agent |
| `default_project` | `null` | Project mặc định |

**Functions:**

| Function | Mô tả |
|---|---|
| `run_sdlc_workflow(user_input, project, tech_stack)` | Gửi workflow 15 bước. Mặc định trả `workflow_id` ngay (chạy nền); Valve `block_until_complete=true` thì poll tới khi kết thúc (`completed` / `failed` / `cancelled`) |
| `run_agent_step(role, user_input, project, tech_stack)` | Chạy 1 agent đơn lẻ (sync) |
| `get_workflow_result(workflow_id, role)` | Lấy output theo workflow ID, lọc theo role. Summary gồm status, vị trí hàng đợi khi `pending`, các bước lỗi (`failed_steps`), trạng thái hủy |
| `cancel_workflow(workflow_id, confirm)` | Hủy workflow đang `pending`/`running` (`POST /workflow/{id}/cancel`). Workflow do `run_sdlc_workflow` khởi chạy **trong cùng cuộc trò chuyện** được hủy ngay; ID khác (vd. xuất hiện trong output/tài liệu) cần `confirm=True` — chỉ đặt khi người dùng trực tiếp yêu cầu hủy đúng ID đó. 404 = không tìm thấy, 409 = đã kết thúc |
| `list_agent_roles()` | Liệt kê tất cả roles, models, thứ tự chạy |

**Ví dụ sử dụng trong chat:**
```
Chạy SDLC workflow: xây dựng module marketplace cho ứng dụng B2B, project=myproject
```

```
Chạy agent sa với yêu cầu: thiết kế kiến trúc hệ thống authentication đa tenant
```

```
Xem kết quả workflow a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

```
Hủy workflow a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

> `workflow_id` phải là UUID đầy đủ (agent-api sinh bằng uuid4) — tool kiểm tra trước khi gọi API. Tool báo HTTP 401 → điền/sửa Valve token (xem [Xác thực API bằng token](#xác-thực-api-bằng-token)).

---

## 14. Neo4j — Graph Enrichment

### Kích hoạt Graph

```env
GRAPH_ENABLED=true
GRAPH_ENTITY_EXTRACTION=false
```

```bash
docker compose restart rag-api
```

> Vừa bật `GRAPH_ENABLED`: lần `POST /ingest` kế tiếp tự dựng graph cho mọi chunk chưa có trong Neo4j (không embed lại). Vừa bật `GRAPH_ENTITY_EXTRACTION` sau khi đã ingest: trích xuất thực thể chỉ chạy cho chunk **mới**, nên chạy `POST /reset-ingest` để trích xuất cho toàn bộ chunk hiện có.
>
> **Enrichment khi truy vấn:** chunk bổ sung từ graph (qua thực thể chung với các chunk Qdrant đã chọn) được **lọc cùng project/module** của câu hỏi — `/ask` với `module` không còn kéo chunk của module khác. Các chunk này xuất hiện trong `sources` với `score_type: "graph"` (score = số thực thể khớp, không so sánh được với điểm khác). **Trích xuất thực thể** chạy theo cửa sổ ~6000 ký tự phủ **toàn bộ** tài liệu (không chỉ phần đầu) rồi gán thực thể vào chunk chứa nó theo ranh giới từ.

### Kiểm tra trạng thái

```bash
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/graph/status | jq
```

```json
{
  "enabled": true,
  "connected": true,
  "neo4j_uri": "bolt://neo4j:7687",
  "entity_extraction": false,
  "stats": {
    "projects": 2,
    "documents": 24,
    "chunks": 892,
    "entities": 0
  }
}
```

### Xem entities (khi `GRAPH_ENTITY_EXTRACTION=true`)

```bash
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" http://localhost:8090/graph/projects/myproject/entities | jq
```

### Neo4j Browser — Cypher Queries

Mở [http://localhost:7474](http://localhost:7474) (user: `neo4j`, password: giá trị `NEO4J_PASSWORD` trong `.env.secrets` — xem bằng `grep '^NEO4J_PASSWORD=' .env.secrets` khi cần, đừng dán vào chat/issue).

```cypher
// Xem toàn bộ graph của một project
MATCH path = (:Project {name:"myproject"})-[:HAS_DOCUMENT]->(:Document)-[:HAS_CHUNK]->(:Chunk)
RETURN path LIMIT 50;

// Thống kê node counts
MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC;

// Top entities được đề cập nhiều nhất (cần GRAPH_ENTITY_EXTRACTION=true)
MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
RETURN e.name, e.type, count(c) AS mentions
ORDER BY mentions DESC LIMIT 20;

// Chunks đề cập một entity cụ thể
MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {name:"BillingPlan"})
RETURN c.source_file, c.chunk_index, c.text LIMIT 10;

// Entities co-occur (xuất hiện cùng nhau trong chunks)
MATCH (e1:Entity)-[:CO_OCCURS_WITH]-(e2:Entity)
RETURN e1.name, e2.name LIMIT 30;

// Xóa toàn bộ graph (reset thủ công)
MATCH (n) DETACH DELETE n;
```

---

## 15. Điều chỉnh model

Tất cả model được quản lý trong `.env`. Sau khi đổi model, chỉ cần restart service — **không cần rebuild image**.

```bash
# Đổi model reasoning — ví dụ nâng BA_MODEL
# 1. Sửa trong .env: BA_MODEL=qwen3.6:35b

# 2. Pull model mới
docker exec ollama ollama pull qwen3.6:35b

# 3. Restart agent-api
docker compose restart agent-api
```

```bash
# Đổi CHAT_MODEL (rag-api)
docker compose restart rag-api

# Đổi EMBEDDING_MODEL — bắt buộc re-ingest toàn bộ
docker compose restart rag-api
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" -X POST http://localhost:8090/reset-ingest | jq
curl -s -H "Authorization: Bearer $RAG_API_TOKEN" -X POST http://localhost:8090/ingest | jq
```

### Quản lý model Ollama

```bash
# Pull model cụ thể
docker exec ollama ollama pull qwen3.6:35b

# Xem tất cả model đã pull
docker exec ollama ollama list

# Xóa model không cần thiết
docker exec ollama ollama rm old-model:tag
```

### Pull toàn bộ model từ `.env`

```bash
grep -E '^(EMBEDDING_MODEL|CHAT_MODEL|CODING_PLANNER_MODEL|BA_MODEL|PM_MODEL|SA_MODEL|TA_MODEL|DA_MODEL|TL_MODEL|FE_MODEL|MOBILE_MODEL|BE_MODEL|DBA_MODEL|TECH_LEAD_MODEL|DEVSECOPS_MODEL|TESTER_MODEL|DESIGNER_MODEL|CLARIFIER_MODEL)=' .env \
  | cut -d= -f2 \
  | sort -u \
  | xargs -I {} docker exec ollama ollama pull "{}"
```

### Cấu hình cho phần cứng yếu (16 GB RAM)

```env
EMBEDDING_MODEL=qwen3-embedding:0.6b
CHAT_MODEL=qwen3.5:9b
BA_MODEL=qwen3.5:9b
PM_MODEL=qwen3.5:9b
SA_MODEL=qwen3.5:9b
TA_MODEL=qwen3.5:9b
DA_MODEL=qwen3.5:9b
TL_MODEL=qwen3.5:9b
FE_MODEL=qwen3.5:9b
MOBILE_MODEL=qwen3.5:9b
BE_MODEL=qwen3.5:9b
DBA_MODEL=qwen3.5:9b
TECH_LEAD_MODEL=qwen3.5:9b
DEVSECOPS_MODEL=qwen3.5:9b
DESIGNER_MODEL=qwen3.5:9b
TESTER_MODEL=qwen3.5:9b
CLARIFIER_MODEL=qwen3.5:9b
CODING_PLANNER_MODEL=granite4.1:3b
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_NUM_PARALLEL=1
OLLAMA_CONTEXT_LENGTH=8192
MAX_FILES_PER_ROLE=3
CLARIFIER_REGEN_LOOPS=0
```

---

## 16. Vận hành Docker

### Khởi động & dừng

```bash
# Khởi động toàn bộ rag-agent-platform
docker compose up -d

# Dừng tất cả (giữ volumes)
docker compose down

# Dừng và xóa volumes — MẤT TOÀN BỘ DỮ LIỆU Ollama + Qdrant + Neo4j
docker compose down -v
```

### Rebuild sau khi cập nhật mã nguồn

```bash
# Rebuild agent-api
docker compose up -d --build agent-api

# Rebuild rag-api
docker compose up -d --build rag-api

# Rebuild cả hai
docker compose up -d --build agent-api rag-api

# Rebuild kèm kéo base image mới nhất (bản vá bảo mật OS) — nên chạy định kỳ
docker compose build --pull agent-api rag-api && docker compose up -d agent-api rag-api
```

> **Bản vá OS (R5a):** Dockerfile của `rag-api`/`agent-api` không còn `apt-get` (trước đây chỉ để cài `curl` cho healthcheck; rag-api còn `apt-get upgrade`) — healthcheck nay dùng `python` có sẵn trong image. Gói hệ điều hành vì vậy chỉ được cập nhật khi **base image** `python:3.1x-slim` được kéo lại: rebuild định kỳ với `--pull` như lệnh trên. `--build` không kèm `--pull` sẽ dùng lại base image đã cache.
>
> Restart/rebuild agent-api **không** mất lịch sử workflow (SQLite trong `./data/memory`). Workflow đang chạy hoặc đang chờ được xếp hàng lại và **chạy tiếp** từ bước chưa xong (`WORKFLOW_RESUME_ON_RESTART=true`, tối đa `WORKFLOW_MAX_RESUME_ATTEMPTS` lần); bước đang chạy dở lúc restart sẽ chạy lại từ đầu (gọi LLM lại). Kiểm tra trước khi rebuild: `curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" localhost:8091/workflows | jq '.workflows[] | select(.status == "running" or .status == "pending")'`.
>
> **Dependency ghim theo hash (L8):** Dockerfile cài từ `requirements.lock` (`pip install --require-hashes`) — mọi gói, kể cả phụ thuộc bắc cầu, có phiên bản + sha256 cố định. `requirements.txt` vẫn là nơi khai báo; sửa nó thì **phải tạo lại lock** (cần [`uv`](https://docs.astral.sh/uv/)) rồi rebuild:
> ```bash
> (cd agent-api && uv pip compile requirements.txt --generate-hashes --python-version 3.12 \
>   --python-platform x86_64-unknown-linux-gnu -o requirements.lock)
> (cd rag-api && uv pip compile requirements.txt --generate-hashes --python-version 3.11 \
>   --python-platform x86_64-unknown-linux-gnu -o requirements.lock)
> ```

### Theo dõi log

```bash
# Tất cả services
docker compose logs -f

# Chỉ agent-api
docker compose logs -f agent-api

# 100 dòng gần nhất
docker compose logs --tail=100 agent-api

# Grep lỗi
docker compose logs agent-api | grep -i error
```

### Quản lý container

```bash
# Restart một service
docker compose restart agent-api

# Xem trạng thái tất cả container
docker compose ps

# Theo dõi tài nguyên CPU/RAM
docker stats

# Vào shell container
docker exec -it agent-api bash
docker exec -it ollama bash

# Xem kết quả healthcheck gần nhất
docker inspect --format '{{json .State.Health}}' rag-api | jq '.Status, .Log[-1]'

# Gọi /health từ BÊN TRONG container — image rag-api/agent-api không có curl, dùng python
docker exec rag-api python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=5).read().decode())"
docker exec agent-api python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8091/health', timeout=5).read().decode())"
```

### Watchtower — Auto-update

```bash
# Nạp token từ .env.secrets vào shell hiện tại (không in ra màn hình).
# Token KHÔNG còn nằm trong .env — xem Bước 1b.
set -a; . ./.env.secrets; set +a

# Trigger update thủ công
curl -s -H "Authorization: Bearer ${WATCHTOWER_HTTP_API_TOKEN}" \
  http://localhost:8080/v1/update

# Xem metrics
curl -s -H "Authorization: Bearer ${WATCHTOWER_HTTP_API_TOKEN}" \
  http://localhost:8080/v1/metrics
```

> `set -a; . ./.env.secrets` export **mọi** secret trong file vào shell đang mở — dùng trong một shell riêng/subshell (`( set -a; . ./.env.secrets; set +a; curl ... )`) nếu không muốn chúng ở lại. Token rỗng hoặc sai → watchtower trả `401`.

> Watchtower chỉ cập nhật container có label `com.centurylinklabs.watchtower.enable=true` (`WATCHTOWER_LABEL_ENABLE=true`) — hiện là `open-webui` và `deunhealth`. Lịch `WATCHTOWER_SCHEDULE` (mặc định `0 0 4 * * *`) tính theo `TZ` truyền vào container watchtower.
>
> - `ollama`, `qdrant`, `neo4j` là service **stateful** → `watchtower.enable=false` để không bị recreate giữa lúc workflow/ingest đang chạy. Cập nhật thủ công khi rảnh: `docker compose pull ollama qdrant neo4j && docker compose up -d ollama qdrant neo4j` (đã pin `*_IMAGE_TAG` thì đổi biến trong `.env` trước — xem [Nhóm phiên bản image](#nhóm-phiên-bản-image)).
> - `rag-api` và `agent-api` dùng local build với `watchtower.enable=false` — dùng `docker compose up -d --build` khi cần cập nhật.

### Truy cập từ máy khác (LAN)

Mặc định mọi cổng chỉ bind `127.0.0.1` — chỉ truy cập được từ chính máy chạy Docker. Để máy khác trong LAN mở **Agent API UI** (`:8091/ui`) và **Open WebUI** (`:8085`):

1. Trong `.env`: đặt `BIND_ADDR=0.0.0.0` **và** `WEBUI_AUTH=true` (Open WebUI không có đăng nhập khi `WEBUI_AUTH=false` — ai vào được cổng là dùng được toàn bộ model/tool).
2. Cũng trong `.env`: thêm IP/tên máy LAN vào `AGENT_ALLOWED_HOSTS`, vd. `AGENT_ALLOWED_HOSTS=localhost,127.0.0.1,agent-api,192.168.1.50,myhost.lan` — Host header không có trong danh sách → **HTTP 400** (chống DNS rebinding).
3. Đảm bảo `.env.secrets` có `AGENT_API_TOKEN` (chạy lại `./scripts/init-secrets.sh` nếu thiếu): agent-api **từ chối khởi động** khi `BIND_ADDR` không phải loopback mà token rỗng.
4. `docker compose up -d agent-api open-webui` để áp dụng binding mới.
5. Mở firewall host cho cổng 8091 / `OPEN_WEBUI_PORT` nếu cần, chỉ trong mạng tin cậy.

> agent-api yêu cầu `Authorization: Bearer $AGENT_API_TOKEN` cho mọi route trừ `GET /health` và trang `/ui` (UI hỏi token ở lần đầu gặp 401) — xem [Xác thực API bằng token](#xác-thực-api-bằng-token). Token đi dạng rõ qua HTTP: chỉ mở `BIND_ADDR=0.0.0.0` trong LAN tin cậy, hoặc đặt sau reverse proxy có TLS.
>
> `ollama`, `qdrant`, `neo4j`, `rag-api` và watchtower API **luôn** chỉ bind `127.0.0.1` (không theo `BIND_ADDR`). Từ máy khác hãy dùng SSH tunnel, ví dụ `ssh -L 8090:127.0.0.1:8090 user@host`. Container khác trên host cũng **không** tới được các cổng này qua `host.docker.internal` — hãy join network `rag-agent-platform_yan` và gọi bằng tên service (`http://rag-api:8090`).

### Cập nhật tài liệu RAG

```bash
# 1. Thêm/sửa file
cp new-spec.md data/raw/myproject/auth/

# 2. Ingest lại (tăng dần — chỉ embed chunk mới/đã sửa, dọn chunk của file đã sửa/xóa)
curl -s -X POST http://localhost:8090/ingest \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"project": "myproject"}' | jq '{upserted, skipped_unchanged, stale_removed}'

#    Ingest tất cả project: jq .details.myproject.upserted

# 3. Kiểm tra
curl -s -X POST http://localhost:8090/ask \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "nội dung spec mới?", "project": "myproject", "module": "auth"}' | jq .answer
```

---

## 17. Troubleshooting

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `rag-api` / `agent-api` crash khi start | Thiếu env var bắt buộc | `docker compose logs rag-api` — tìm `RuntimeError` |
| `docker compose up` báo `env file .../.env.secrets not found` | Chưa tạo file secret (cài mới, hoặc vừa pull bản có `.env.secrets`) | Chạy `scripts/init-secrets.sh` bằng user thường — bản cài cũ xem [Nâng cấp bản cài cũ](#nâng-cấp-bản-cài-cũ--chuyển-secret-sang-envsecrets) |
| `docker compose` báo `permission denied` khi đọc `.env.secrets` | File được tạo bằng `sudo` nên thuộc root | `sudo chown "$USER": .env.secrets && chmod 600 .env.secrets`; lần sau chạy `scripts/init-secrets.sh` không có sudo |
| `scripts/init-secrets.sh` báo `.env.secrets đã tồn tại nhưng KHÔNG dùng được` (kèm tên key rỗng/thiếu) | File tạo tay — vd. copy nguyên `.env.secrets.example` (giá trị rỗng). Chạy stack với file đó thì watchtower nhận token rỗng, neo4j không nhận mật khẩu khởi tạo, rag-api đăng nhập Neo4j bằng chuỗi rỗng | `mv .env.secrets .env.secrets.broken && scripts/init-secrets.sh`; volume `neo4j_data` đã có dữ liệu thì đổi mật khẩu DB bằng `scripts/rotate-neo4j-password.sh` |
| HTTP **401** từ rag-api / agent-api (`curl`, UI, Open WebUI tool) | Thiếu/sai header `Authorization: Bearer ...` | `set -a; . ./.env.secrets; set +a` rồi thêm `-H "Authorization: Bearer $RAG_API_TOKEN"` (8090) / `$AGENT_API_TOKEN` (8091); UI: nút **🔑 Token**; Open WebUI: Valve `rag_api_token` / `agent_api_token` — xem [Xác thực API bằng token](#xác-thực-api-bằng-token) |
| HTTP **400** `Invalid host header` | Host header (IP/tên máy dùng để mở UI) không có trong `ALLOWED_HOSTS` | Thêm IP/tên máy vào `AGENT_ALLOWED_HOSTS` (hoặc `RAG_ALLOWED_HOSTS`) trong `.env`, rồi `docker compose up -d agent-api` |
| agent-api từ chối khởi động, log `RuntimeError` nhắc `AGENT_API_TOKEN` | `BIND_ADDR` không phải loopback (vd. `0.0.0.0`) mà `AGENT_API_TOKEN` rỗng | Chạy lại `scripts/init-secrets.sh` (bổ sung token còn thiếu) rồi `docker compose up -d agent-api` |
| agent-api lỗi `Permission denied` khi ghi `/data/memory` hoặc `/data/artifacts` (SQLite, JSONL, artifact) | Container chạy non-root (uid 10001), thư mục host thuộc user khác | `mkdir -p data/memory data/artifacts && sudo chown -R 10001:10001 data/memory data/artifacts` rồi khởi động lại |
| HTTP **429** khi gửi workflow / `/agent/{role}` | Hàng đợi đã đủ `WORKFLOW_MAX_QUEUE` run đang chờ | Chờ run hiện tại xong rồi gửi lại; tăng `WORKFLOW_MAX_QUEUE` (`0` = không giới hạn) |
| HTTP **413** | Body request vượt `MAX_REQUEST_BYTES` (mặc định 1 MiB) | Rút gọn `user_input`, hoặc tăng `MAX_REQUEST_BYTES` |
| HTTP **409** từ `/ingest` / `/reset-ingest` | Project đang được ingest bởi request/job khác | Chờ lần ingest kia xong (job nền: `GET /ingest/jobs/{job_id}`) rồi chạy lại |
| `reset_applied: false` sau `/reset-ingest` | Có batch embed lỗi → reset blue/green bị hủy, index cũ giữ nguyên | Đọc `batch_error` (Ollama, model chưa pull...), sửa rồi chạy lại `/reset-ingest` |
| Log rag-api cảnh báo `định dạng CŨ (chỉ dense)` / `index_format: "legacy"` | Collection tạo trước bản hybrid search | `POST /reset-ingest` một lần cho project đó |
| Lỗi 500 từ rag-api | Lỗi nội bộ — body chỉ có `request_id` (không lộ chi tiết) | `docker compose logs rag-api \| grep <request_id>` |
| `/ask` trả về 404 "chưa được ingest" | Chưa chạy `/ingest` | `curl -X POST localhost:8090/ingest -H "Authorization: Bearer $RAG_API_TOKEN" -H "Content-Type: application/json" -d '{"project":"..."}'` |
| `/ingest` trả về `"status": "empty"` | Không có subfolder trong `data/raw/` | Tạo subfolder và đặt file vào đó |
| `/ask` với `module` không trả kết quả | Module sai tên hoặc chưa ingest | Tên module = tên thư mục con chính xác |
| Ingest chậm | `INGEST_EMBED_WORKERS` quá thấp | Tăng bằng giá trị `OLLAMA_NUM_PARALLEL`; restart `rag-api` |
| Embedding timeout | Model chưa được pull, hoặc embed batch lớn trên máy chậm | Pull lại `EMBEDDING_MODEL`; tăng `RAG_TIMEOUT` (rag-api) |
| Ingest trả `failed_batches` > 0 / có `batch_error` | Ollama không phản hồi, embed lỗi sau `INGEST_EMBED_RETRIES` lần thử, hoặc lệch dimension (đổi `EMBEDDING_MODEL`) | Đọc `batch_error`; lệch dimension → `POST /reset-ingest`. Chunk lỗi chưa có vector, ingest lại sẽ embed bù |
| SDLC workflow `status=failed` | Xem field `error` | `curl .../workflow/{id} \| jq .error` |
| Workflow `failed` với lỗi "Bị gián đoạn do agent-api khởi động lại" (…"đã hết số lần tự chạy tiếp") | agent-api restart/rebuild khi workflow đang chạy hoặc đang chờ, và `WORKFLOW_RESUME_ON_RESTART=false` hoặc đã chạy tiếp quá `WORKFLOW_MAX_RESUME_ATTEMPTS` lần | Mặc định run được tự chạy tiếp từ bước chưa xong; nếu vẫn `failed` thì gửi lại workflow. Output các bước đã xong vẫn xem được |
| Workflow `failed` với lỗi "Ollama lỗi hạ tầng liên tiếp (circuit breaker mở)" | `LLM_CIRCUIT_BREAKER_THRESHOLD` lời gọi LLM liên tiếp lỗi hạ tầng (Ollama down, timeout, 5xx) sau khi đã retry | Kiểm tra `docker compose ps ollama` / `logs ollama`, rồi gửi lại workflow; `/agent/{role}` trả 503 trong trường hợp này |
| Workflow đứng ở `pending` lâu | Đang có workflow khác chạy (`WORKFLOW_CONCURRENCY=1`) | Xem `queue_position`; chờ hoặc hủy workflow đang chạy (`POST /workflow/{id}/cancel`) |
| Đã hủy nhưng workflow vẫn `running` | Lời gọi LLM hiện tại chạy nốt (hủy được kiểm tra giữa các file và trước mỗi lời gọi LLM, không ngắt giữa một lời gọi) | Chờ lời gọi hiện tại xong — `cancel_requested: true`, sau đó `status=cancelled` |
| agent-api dừng ngay khi khởi động, log lỗi SQLite | Không mở được `WORKFLOW_DB_PATH` (sai quyền, file hỏng) | Sửa quyền `./data/memory` (`sudo chown -R 10001:10001 data/memory`), hoặc xóa file DB (mất lịch sử trong DB; artifact vẫn còn) rồi khởi động lại |
| Step output bắt đầu bằng `[LỖI` | LLM timeout, model chưa pull, hoặc coding agent không sinh được file nào — xem section `⚠️ File generation errors` | Kiểm tra model; tăng `OLLAMA_REQUEST_TIMEOUT`; xem `jq .failed_steps` |
| Output có section `⚠️ File generation errors` | Một số file lỗi: timeout, lỗi Ollama, model trả rỗng hoặc chạm trần `num_predict` giữa lúc suy luận | File lỗi không được lưu; tăng `OLLAMA_REQUEST_TIMEOUT` / `FILEGEN_NUM_PREDICT`; đặt `FILEGEN_THINK=false` nếu model suy luận quá dài |
| Bước LLM bị timeout sau khi cập nhật (trước đây chạy được) | `OLLAMA_REQUEST_TIMEOUT` nay mới thực sự được áp dụng (trước đây timeout vô hạn) | Máy chậm / chạy CPU: tăng `OLLAMA_REQUEST_TIMEOUT` (giới hạn thời gian tới token đầu tiên và khoảng lặng giữa hai chunk) |
| Log agent-api có cảnh báo `chạm trần ...` | Output bị cắt ở trần `num_predict` | Tăng `PLANNER_NUM_PREDICT` / `FILEGEN_NUM_PREDICT` / `REPORT_NUM_PREDICT` (≤ `OLLAMA_CONTEXT_LENGTH`) |
| UI hiện banner vàng "Mất kết nối tới agent-api…" | agent-api đang restart hoặc mạng chập chờn (5xx / không kết nối được) | UI tự thử lại (tối đa 30s một lần) và giữ dữ liệu đang xem; `docker compose ps agent-api` |
| UI hiện "Không định dạng được markdown" | Không tải được `marked`/`DOMPurify` từ `/ui/static/vendor/` | Kiểm tra file trong `agent-api/static/vendor/` rồi rebuild agent-api; output vẫn hiện dạng văn bản thô |
| Output chứa `<think>...</think>` thô | Model reasoning chưa nhận diện | Tên model phải chứa: `phi4-mini-reasoning`, `phi4-reasoning`, `qwq`, `deepseek-r1`, `qwen3`, `north-mini-code`, `gemma4` hoặc `mistral-medium-3.5` |
| `user_input` bị cắt ngắn | Input > 10.000 ký tự | Chia nhỏ input |
| `workflow_runs.jsonl` không được tạo | Volume chưa mount | Kiểm tra `./data/memory:/data/memory` trong docker-compose |
| Artifacts không được lưu | Volume chưa mount | Kiểm tra `./data/artifacts:/data/artifacts` trong docker-compose |
| Open WebUI không gọi được rag-api | URL dùng `localhost` / `host.docker.internal` thay vì hostname nội bộ (rag-api chỉ bind `127.0.0.1` trên host), hoặc Open WebUI không cùng network | Valve `rag_api_url` = `http://rag-api:8090`; Open WebUI ở container/compose khác: `docker network connect rag-agent-platform_yan <container>` |
| Open WebUI không gọi được agent-api | URL dùng `localhost` / `host.docker.internal`, hoặc Open WebUI không cùng network | Valve `agent_api_url` = `http://agent-api:8091`; Open WebUI ở container/compose khác: `docker network connect rag-agent-platform_yan <container>` |
| Tool `yan_knowledge_base` báo timeout dù rag-api vẫn đang trả lời | Valve `timeout` cũ (120) nhỏ hơn `OLLAMA_REQUEST_TIMEOUT` của rag-api — Ollama vẫn sinh tiếp và chiếm slot | Dán lại tool bản mới và đặt Valve `timeout` ≥ `curl -s localhost:8090/health \| jq .ollama_request_timeout` + thời gian truy hồi (mặc định 1260) |
| Máy khác trong LAN không mở được UI | Cổng chỉ bind `127.0.0.1` (mặc định) | Đặt `BIND_ADDR=0.0.0.0` + `WEBUI_AUTH=true` — xem [Truy cập từ máy khác (LAN)](#truy-cập-từ-máy-khác-lan) |
| `curl localhost:6333` / `:8090` từ máy khác bị từ chối | Hạ tầng luôn chỉ bind `127.0.0.1` | Chạy curl trên chính host hoặc dùng SSH tunnel |
| Neo4j không kết nối | Container chưa sẵn sàng (JVM đang khởi động / lần đầu khởi tạo database) | Chờ `docker compose ps` báo neo4j `healthy`; `docker compose logs neo4j` |
| Cypher báo `There is no procedure with the name apoc...` | Neo4j chạy không plugin (D5a) — rag-api không dùng APOC | Query tự viết trong Neo4j Browser: dùng Cypher thuần. Thật sự cần APOC thì thêm `NEO4J_PLUGINS: '["apoc"]'` vào `environment:` của neo4j (cần internet lúc tạo container) |
| `dependency failed to start: container qdrant is unhealthy` | Qdrant chưa mở cổng 6333 sau ~1 phút | `docker compose logs qdrant` (thường do volume `qdrant_storage` hỏng / thiếu quyền) |
| Biến trong `.env` không có tác dụng | Biến chưa được khai báo trong `environment:` của service | Thêm vào `docker-compose.yml`; chạy `pytest tests/test_config_wiring.py` để kiểm tra |
| `/graph/status` → `connected: false` (log rag-api: `Neo4j ping failed ... unauthorized`) | `NEO4J_PASSWORD` trong `.env.secrets` khác mật khẩu đang lưu trong volume `neo4j_data` (`NEO4J_AUTH` chỉ áp dụng cho volume rỗng — vd. vừa sinh mật khẩu mới cho bản cài cũ) | `scripts/rotate-neo4j-password.sh` (nhập mật khẩu cũ) rồi `docker compose up -d`; nếu user đang bị khóa tạm do đăng nhập sai liên tục thì chờ vài giây rồi chạy lại |
| `graph_chunks_saved: 0` sau ingest | `GRAPH_ENABLED=false`, hoặc không có chunk nào mới/đã sửa (ingest tăng dần không ghi lại Chunk đã có trong Neo4j) | Bình thường nếu `upserted: 0` và `skipped_unchanged` > 0; nếu không, đổi `GRAPH_ENABLED=true` + rebuild `rag-api` |
| Workflow mất > 60 phút / output có `[Timeout: vượt Ns, dừng sớm]` | Model nặng hoặc tài nguyên thiếu; chạm `WORKFLOW_MAX_SECONDS` (mặc định 7200) | Giảm song song; dùng model nhỏ hơn; chỉnh `WORKFLOW_MAX_SECONDS` (`0` = không giới hạn) |
| `docker compose build` lỗi `THESE PACKAGES DO NOT MATCH THE HASHES` / thiếu hash | Image cài từ `requirements.lock` với `--require-hashes`; đã sửa `requirements.txt` mà chưa sinh lại lock | Sinh lại `requirements.lock` bằng `uv pip compile ... --generate-hashes` — xem [Rebuild sau khi cập nhật mã nguồn](#rebuild-sau-khi-cập-nhật-mã-nguồn) |
| `GET /workflow/{id}` trả 404 | Sai ID, hoặc workflow đã bị xóa khỏi SQLite (giữ 500 workflow mới nhất) mà không còn artifact/dòng JSONL nào trên disk | Kiểm tra ID qua `GET /workflows?limit=500`; workflow cũ có artifact vẫn xem được (dựng lại từ disk) |
| Clarifier regen không hoạt động | `CLARIFIER_REGEN_LOOPS=0` | Kiểm tra env var; xem log `grep "Clarifier regen"` |
| Task Completion Checklist thiếu | TL output không có bảng task board | Kiểm tra TL agent đã chạy thành công và sinh §4/§5/§6/§7 |

---

## 18. Danh mục URL dịch vụ

> Các URL dưới đây chỉ mở được **trên chính máy chạy Docker** (bind `127.0.0.1`). Route của RAG API / Agent API (trừ `/health` và `/ui`) cần header `Authorization: Bearer <token>` — xem [Xác thực API bằng token](#xác-thực-api-bằng-token). Open WebUI và Agent API mở được từ LAN khi `BIND_ADDR=0.0.0.0` — xem [Truy cập từ máy khác (LAN)](#truy-cập-từ-máy-khác-lan).

| Service | URL | Mô tả |
|---|---|---|
| **Open WebUI** | http://localhost:8085 | Giao diện chat chính |
| **RAG API** | http://localhost:8090 | FastAPI root |
| **RAG API Swagger** | http://localhost:8090/docs | Swagger UI — thử API trực tiếp |
| **RAG API ReDoc** | http://localhost:8090/redoc | ReDoc documentation |
| **RAG API Metrics** | http://localhost:8090/metrics | Prometheus metrics *(cần `RAG_API_TOKEN`)* |
| **Agent API** | http://localhost:8091 | SDLC Orchestrator root |
| **Agent API UI** | http://localhost:8091/ui | SDLC Workflow web interface |
| **Agent API Swagger** | http://localhost:8091/docs | Swagger UI — thử API trực tiếp |
| **Agent API Readiness** | http://localhost:8091/health/ready | Kiểm tra Ollama + SQLite, 503 khi chưa sẵn sàng *(cần `AGENT_API_TOKEN`)* |
| **Agent API Metrics** | http://localhost:8091/metrics | Prometheus metrics *(cần `AGENT_API_TOKEN`)* |
| **Ollama API** | http://localhost:11434 | LLM inference API |
| **Qdrant Dashboard** | http://localhost:6333/dashboard | Vector DB dashboard |
| **Qdrant REST** | http://localhost:6333 | Qdrant REST API |
| **Qdrant gRPC** | localhost:6334 | Qdrant gRPC endpoint |
| **Neo4j Browser** | http://localhost:7474 | Graph DB browser UI |
| **Neo4j Bolt** | bolt://localhost:7687 | Neo4j driver connection |
| **Watchtower** | http://localhost:8080 *(cần `WATCHTOWER_HTTP_API_TOKEN` trong `.env.secrets`)* | HTTP API: `/v1/update`, `/v1/metrics` — xem [Watchtower — Auto-update](#watchtower--auto-update) |
| **Deunhealth** | *(không publish cổng)* | Health watchdog — `network_mode: none`, xem `docker compose logs deunhealth` |

---

## 19. Phát triển, test & CI

Test, lint và type check chạy **không cần Docker** (Ollama/Qdrant/Neo4j đều được mock). Dùng Python 3.11 và cài dependency của cả hai service:

```bash
python -m pip install pytest ruff mypy==2.4.1
python -m pip install -r rag-api/requirements.txt -r agent-api/requirements.txt
```

> Môi trường dev/CI cài từ `requirements.txt`; còn **image Docker** cài từ `requirements.lock` (pin + hash, `pip install --require-hashes`). Sửa `requirements.txt` thì phải sinh lại lock — lệnh ở [Rebuild sau khi cập nhật mã nguồn](#rebuild-sau-khi-cập-nhật-mã-nguồn). Đo chất lượng truy hồi (recall@k, MRR) trên dữ liệu đã ingest: [`eval/`](eval/README.md).

| Bước | Lệnh | Cấu hình |
|---|---|---|
| Unit test | `python -m pytest -q` | `[tool.pytest.ini_options]` trong `pyproject.toml` (thư mục `tests/`) |
| Lint | `ruff check rag-api agent-api open-webui-tools tests` | `[tool.ruff]` |
| Type check | Vòng lặp bên dưới | `[tool.mypy]` (Python 3.11, `ignore_missing_imports`, `explicit_package_bases`, `warn_unused_ignores`) |

`agent-api/app.py` và `rag-api/app.py` trùng tên module `app`, nên mypy chạy **riêng từng thư mục service** (import phẳng như trong container) — CI chạy đúng lệnh này:

```bash
for d in agent-api rag-api open-webui-tools; do
  (cd "$d" && python -m mypy --config-file ../pyproject.toml *.py)
done
```

**CI** (`.github/workflows/ci.yml`) chạy trên mỗi push vào `main`/`develop` và mỗi pull request, với Python 3.11 và 3.12: cài tooling (`mypy==2.4.1`) + dependency của rag-api/agent-api → `ruff` → `mypy` (cả 3 thư mục, báo hết lỗi rồi mới fail) → `pytest`.

Một số test đáng chú ý khi sửa code:

| Test | Kiểm tra |
|---|---|
| `tests/test_config_wiring.py` | Mọi env var code đọc đều được truyền qua khối `environment:` (hoặc `env_file: .env.secrets`) của service trong `docker-compose.yml`; `.env` không chứa giá trị secret, `.env.secrets` bị gitignore, mỗi secret chỉ tới đúng service dùng nó; `scripts/init-secrets.sh` (không ghi đè, quyền 600, không in secret, file đã có mà thiếu/rỗng key → lỗi, bỏ qua `NEO4J_PASSWORD` trong môi trường — giữ mật khẩu chỉ qua `KEEP_NEO4J_PASSWORD`) và `scripts/rotate-neo4j-password.sh` (secret chỉ qua env/stdin, xác minh mật khẩu mới sau ALTER, phân biệt "không gọi được Docker" với "container không chạy", chạy với `docker` giả); image bên thứ ba pin được qua `*_IMAGE_TAG`; neo4j không cài plugin; healthcheck của `rag-api`/`agent-api` dùng `python` (không curl) và được chạy thật với server HTTP tạm |
| `tests/test_role_registry*.py` | Bảng hành vi dẫn xuất từ `AgentConfig` và các bất biến của role registry |
| `tests/test_workflow_queue*.py` | Hàng đợi FIFO, `WORKFLOW_CONCURRENCY`, hủy workflow và các race hủy/hoàn tất |
| `tests/test_workflow_store.py` | SQLite store, retention 500 bản ghi, khôi phục sau restart |
| `tests/test_agent_app.py` | Endpoint agent-api (`/health`, `/agents`, `/agent/{role}`, `/workflow/*`, `/workflows`, artifacts, `/ui`, `/ui/static`) + recovery lúc khởi động |
| `tests/test_rag_api_endpoints.py` | Endpoint rag-api (`/ingest`, `/reset-ingest`, `/ask`, `/retrieve`, `/projects`, `/graph/status`, entities) và `_query_rag` của agent-api |
| `tests/test_workflow_ui.py` | UI `/ui`: không CDN, file vendor + LICENSE + phiên bản, trạng thái/poll, `STEPS` khớp `WORKFLOW_STEPS`/`AGENTS`, truy cập bằng bàn phím, thu hồi URL tải zip trễ (phần chạy JS của trang cần `node`; tự skip nếu không có) |
| `tests/test_ingest_incremental*.py` | Ingest tăng dần, `skipped_unchanged`, `stale_removed`, reset an toàn khi Ollama lỗi |
