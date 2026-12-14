# Đánh giá truy hồi (retrieval eval)

Thư mục này chứa công cụ đo chất lượng truy hồi của `rag-api` (`POST /retrieve`) trên một
**golden set** — tập câu hỏi kèm tài liệu đúng. Dùng nó mỗi khi thay đổi những thứ ảnh hưởng
đến truy hồi: `EMBEDDING_MODEL`, `EMBED_QUERY_INSTRUCTION`, `CHUNK_SIZE`/`CHUNK_OVERLAP`/
`CHUNK_LENGTH_UNIT`, `RAG_CANDIDATE_POOL`, reranker (`RERANKER_*`), ngưỡng
(`RAG_SCORE_THRESHOLD`, `RERANK_SCORE_THRESHOLD`)… So sánh số liệu trước/sau thay vì đoán.

## Định dạng golden set (JSONL)

Mỗi dòng là một object JSON:

```json
{"question": "Luồng refresh token hoạt động thế nào?",
 "project": "crm",
 "module": "auth",
 "expected": [{"relative_path": "auth/login.md", "contains": "refresh token"}]}
```

| Trường | Bắt buộc | Ý nghĩa |
|---|---|---|
| `question` | có | Câu hỏi như người dùng thật sẽ hỏi |
| `project` | nên có | Project cần tìm (bỏ trống = tìm mọi project) |
| `module` | không | Lọc theo module (thư mục con cấp 1 trong project) |
| `expected` | có | Danh sách tài liệu đúng. `relative_path` = đường dẫn tương đối trong `data/raw/<project>/` (giống trường `relative_path` mà `/retrieve` trả về) |
| `expected[].contains` | không | Chuỗi phải xuất hiện trong `preview` của chunk (~300 ký tự đầu) — dùng khi một file dài có nhiều phần và chỉ một phần là đáp án |

Dòng trống và dòng bắt đầu bằng `//` được bỏ qua. Xem ví dụ: [`golden.example.jsonl`](golden.example.jsonl).

## Chạy

```bash
export RAG_API_TOKEN=...            # cùng token với rag-api
python eval/run_retrieval_eval.py eval/golden.jsonl --url http://localhost:8090 --top-k 5 -v
```

Tùy chọn:

- `--top-k N` — số kết quả lấy về và dùng để tính chỉ số (mặc định 5; nên đặt bằng `RAG_TOP_K`).
- `--min-recall 0.8` — thoát mã 1 nếu recall@k tổng < 0.8 (dùng làm cổng chặn trong CI).
- `--json` — in kết quả dạng JSON để lưu lại/so sánh.
- `-v` — liệt kê các câu hỏi bị trượt (không có tài liệu đúng nào trong top-k).

Script chỉ cần thư viện chuẩn của Python và `httpx` (đã có trong `rag-api/requirements.txt`).

## Ý nghĩa các chỉ số

- **recall@k** — trung bình tỷ lệ tài liệu đúng nằm trong top-k. Câu có 2 tài liệu đúng, tìm
  được 1 → 0.5.
- **MRR** (Mean Reciprocal Rank) — trung bình `1/hạng` của kết quả đúng đầu tiên (đúng ở hạng 1
  → 1.0, hạng 2 → 0.5, không có → 0). Phản ánh tài liệu đúng có nằm ở đầu hay không — quan trọng
  vì LLM chú ý phần đầu context nhiều hơn.
- **hit-rate** — tỷ lệ câu hỏi có ít nhất một tài liệu đúng trong top-k.

Graph context (`score_type = "graph"`) không được tính — đó là phần mở rộng, không phải kết quả
xếp hạng.

## Cách xây golden set 30–50 câu

1. **Lấy câu hỏi thật.** Ưu tiên câu người dùng đã hỏi qua Open WebUI/agent (log, ticket, chat
   nội bộ). Tránh tự viết câu hỏi bằng cách copy nguyên văn tiêu đề tài liệu — như vậy truy hồi
   quá dễ và số liệu đẹp giả.
2. **Phủ đều.** Mỗi project quan trọng ≥ 10 câu; trải qua các module và các loại file (Markdown,
   code, PDF). Tỷ lệ gợi ý:
   - ~40% câu hỏi khái niệm/quy trình ("luồng thanh toán chạy thế nào?").
   - ~30% câu hỏi định danh chính xác: tên hàm, class, bảng, mã lỗi, biến môi trường
     (`TenantGuard`, `ERR_402`, `tenant_id`) — đây là chỗ hybrid (sparse) phát huy tác dụng.
   - ~20% câu hỏi tiếng Việt có dấu/không dấu, viết tắt, cách gọi khác với tài liệu.
   - ~10% câu hỏi **không có đáp án** trong tài liệu — chạy riêng để chỉnh ngưỡng
     (`RAG_SCORE_THRESHOLD`/`RERANK_SCORE_THRESHOLD`): kỳ vọng `/retrieve` trả rỗng. (Script này
     chỉ đo câu có `expected`; câu không đáp án nên kiểm tra thủ công hoặc bằng file riêng.)
3. **Gán đáp án bằng tay.** Mở tài liệu, xác định file (và đoạn) trả lời được câu hỏi. Chỉ liệt kê
   tài liệu *thực sự* trả lời được; nếu nhiều file cùng trả lời, liệt kê tất cả (recall tính theo
   tỷ lệ). Dùng `contains` khi file dài và chỉ một phần là đáp án — chọn cụm từ nằm ở đầu chunk.
4. **Người thứ hai rà lại** ~20% số câu để bắt đáp án sai/thiếu.
5. **Đóng băng & đánh phiên bản.** Commit file golden (vd. `eval/golden.jsonl`) cùng commit
   thay đổi cấu hình; ghi số liệu baseline vào PR. Khi tài liệu thay đổi lớn (đổi tên/đổi chỗ file)
   cập nhật `relative_path` tương ứng.
6. **Sau mỗi thay đổi lớn** (đổi model embedding, chunking…) nhớ chạy `POST /reset-ingest` trước
   khi đo — nếu không, bạn đang đo index cũ.

Mốc tham khảo cho tài liệu kỹ thuật nội bộ: recall@5 ≥ 0.8 và MRR ≥ 0.6 là chấp nhận được; hit-rate
thấp hơn nhiều so với recall thường là dấu hiệu chunk quá lớn hoặc câu hỏi định danh bị bỏ lỡ.
