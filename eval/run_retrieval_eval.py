#!/usr/bin/env python3
"""Đánh giá chất lượng truy hồi của rag-api trên một golden set (M14).

Golden set: file JSONL, mỗi dòng một câu hỏi:

    {"question": "...", "project": "crm", "module": "auth",          # module tùy chọn
     "expected": [{"relative_path": "auth/login.md", "contains": "refresh token"}]}

- Một source khớp một expected khi `relative_path` trùng (so sánh sau khi chuẩn hóa "\\" → "/")
  VÀ (nếu có `contains`) preview của source chứa chuỗi đó (không phân biệt hoa/thường).
  Lưu ý preview chỉ là ~300 ký tự đầu chunk → `contains` nên là cụm từ ở đầu đoạn.
- Chỉ source dạng vector (score_type ≠ "graph") được tính — graph context là phần bổ sung.

Chỉ số (mỗi project + tổng):
- recall@k : trung bình (số expected tìm thấy trong top-k / số expected).
- MRR      : trung bình 1/hạng của source khớp ĐẦU TIÊN (0 nếu không khớp).
- hit-rate : tỷ lệ câu hỏi có ít nhất một expected nằm trong top-k.

Ví dụ:
    RAG_API_TOKEN=... python eval/run_retrieval_eval.py eval/golden.example.jsonl \\
        --url http://localhost:8090 --top-k 5 --min-recall 0.8

Thoát mã 1 khi recall@k tổng < --min-recall; mã 2 khi golden set lỗi/không gọi được API.
Chỉ dùng thư viện chuẩn + httpx (đã có trong requirements của rag-api).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class GoldenItem:
    question: str
    project: str | None
    module: str | None
    expected: list[dict[str, str]]
    line: int = 0


@dataclass
class ItemResult:
    project: str
    recall: float
    reciprocal_rank: float
    hit: bool


@dataclass
class Summary:
    count: int = 0
    recall: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    per_project: dict[str, dict[str, float]] = field(default_factory=dict)


def load_golden(lines: Iterable[str]) -> list[GoldenItem]:
    """Đọc JSONL (bỏ dòng trống và dòng bắt đầu bằng //). Raise ValueError nếu sai định dạng."""
    items: list[GoldenItem] = []
    for no, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text or text.startswith("//"):
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"dòng {no}: JSON không hợp lệ ({exc.msg})") from exc
        question = obj.get("question")
        expected = obj.get("expected")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"dòng {no}: thiếu 'question'")
        if not isinstance(expected, list) or not expected:
            raise ValueError(f"dòng {no}: 'expected' phải là danh sách không rỗng")
        for exp in expected:
            if not isinstance(exp, dict) or not isinstance(exp.get("relative_path"), str):
                raise ValueError(f"dòng {no}: mỗi expected cần 'relative_path'")
        items.append(GoldenItem(question=question, project=obj.get("project"), module=obj.get("module"),
                                expected=expected, line=no))
    return items


def _norm_path(path: Any) -> str:
    return str(path or "").replace("\\", "/").strip().removeprefix("./").lstrip("/")


def source_matches(source: dict[str, Any], expected: dict[str, str]) -> bool:
    if _norm_path(source.get("relative_path")) != _norm_path(expected.get("relative_path")):
        return False
    needle = (expected.get("contains") or "").casefold()
    return not needle or needle in str(source.get("preview") or "").casefold()


def score_item(sources: list[dict[str, Any]], expected: list[dict[str, str]], k: int) -> tuple[float, float, bool]:
    """(recall@k, reciprocal rank, hit) cho một câu hỏi. *sources* theo thứ tự hạng."""
    ranked = [s for s in sources if s.get("score_type") != "graph"][:k]
    found = sum(1 for exp in expected if any(source_matches(s, exp) for s in ranked))
    recall = found / len(expected) if expected else 0.0
    rr = 0.0
    for rank, src in enumerate(ranked, start=1):
        if any(source_matches(src, exp) for exp in expected):
            rr = 1.0 / rank
            break
    return recall, rr, found > 0


def summarise(results: list[ItemResult]) -> Summary:
    def agg(rs: list[ItemResult]) -> dict[str, float]:
        n = len(rs)
        return {
            "count": float(n),
            "recall": sum(r.recall for r in rs) / n if n else 0.0,
            "mrr": sum(r.reciprocal_rank for r in rs) / n if n else 0.0,
            "hit_rate": sum(1 for r in rs if r.hit) / n if n else 0.0,
        }

    by_project: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by_project[r.project].append(r)
    total = agg(results)
    return Summary(
        count=len(results),
        recall=total["recall"],
        mrr=total["mrr"],
        hit_rate=total["hit_rate"],
        per_project={p: agg(rs) for p, rs in sorted(by_project.items())},
    )


def _retrieve(client: Any, url: str, item: GoldenItem, top_k: int) -> list[dict[str, Any]]:
    body: dict[str, Any] = {"question": item.question, "top_k": top_k}
    if item.project:
        body["project"] = item.project
    if item.module:
        body["module"] = item.module
    resp = client.post(f"{url.rstrip('/')}/retrieve", json=body)
    resp.raise_for_status()
    return list(resp.json().get("sources") or [])


def run(items: list[GoldenItem], client: Any, url: str, top_k: int, verbose: bool = False) -> Summary:
    results: list[ItemResult] = []
    for item in items:
        sources = _retrieve(client, url, item, top_k)
        recall, rr, hit = score_item(sources, item.expected, top_k)
        results.append(ItemResult(project=item.project or "(all)", recall=recall, reciprocal_rank=rr, hit=hit))
        if verbose and not hit:
            got = ", ".join(_norm_path(s.get("relative_path")) for s in sources[:top_k]) or "—"
            print(f"  MISS dòng {item.line}: {item.question[:80]!r} → {got}", file=sys.stderr)
    return summarise(results)


def format_summary(summary: Summary, top_k: int) -> str:
    header = f"{'project':<24} {'n':>4} {'recall@' + str(top_k):>10} {'MRR':>7} {'hit-rate':>9}"
    lines = [header, "-" * len(header)]
    for project, m in summary.per_project.items():
        lines.append(f"{project:<24} {int(m['count']):>4} {m['recall']:>10.3f} {m['mrr']:>7.3f} {m['hit_rate']:>9.3f}")
    lines.append("-" * len(header))
    lines.append(f"{'TỔNG':<24} {summary.count:>4} {summary.recall:>10.3f} {summary.mrr:>7.3f} {summary.hit_rate:>9.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Đo recall@k / MRR / hit-rate của rag-api /retrieve.")
    parser.add_argument("golden", help="File golden set JSONL")
    parser.add_argument("--url", default=os.environ.get("RAG_API_URL", "http://localhost:8090"))
    parser.add_argument("--token", default=os.environ.get("RAG_API_TOKEN", ""),
                        help="Bearer token (mặc định lấy từ env RAG_API_TOKEN)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--min-recall", type=float, default=None,
                        help="Thoát mã 1 nếu recall@k tổng thấp hơn ngưỡng này (dùng cho CI)")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="Liệt kê câu hỏi bị trượt")
    args = parser.parse_args(argv)

    try:
        with open(args.golden, encoding="utf-8") as fh:
            items = load_golden(fh)
    except (OSError, ValueError) as exc:
        print(f"Lỗi golden set: {exc}", file=sys.stderr)
        return 2
    if not items:
        print("Golden set rỗng.", file=sys.stderr)
        return 2

    import httpx

    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    try:
        with httpx.Client(timeout=args.timeout, headers=headers) as client:
            summary = run(items, client, args.url, args.top_k, verbose=args.verbose)
    except httpx.HTTPError as exc:
        print(f"Gọi rag-api thất bại: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({"top_k": args.top_k, "count": summary.count, "recall": summary.recall,
                          "mrr": summary.mrr, "hit_rate": summary.hit_rate,
                          "per_project": summary.per_project}, ensure_ascii=False, indent=2))
    else:
        print(format_summary(summary, args.top_k))
    if args.min_recall is not None and summary.recall < args.min_recall:
        print(f"recall@{args.top_k}={summary.recall:.3f} < --min-recall {args.min_recall}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
