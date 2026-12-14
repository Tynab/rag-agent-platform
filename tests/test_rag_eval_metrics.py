"""M14 — toán học chỉ số của eval/run_retrieval_eval.py (recall@k, MRR, hit-rate) và CLI."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("rag_eval_runner", ROOT / "eval" / "run_retrieval_eval.py")
ev = importlib.util.module_from_spec(_spec)
sys.modules["rag_eval_runner"] = ev  # dataclass cần module có trong sys.modules
_spec.loader.exec_module(ev)


def src(path, preview="", score_type="rrf"):
    return {"relative_path": path, "preview": preview, "score_type": score_type}


def test_score_item_recall_mrr_hit():
    expected = [{"relative_path": "a.md"}, {"relative_path": "b.md"}]
    sources = [src("x.md"), src("b.md"), src("y.md"), src("a.md")]
    assert ev.score_item(sources, expected, k=4) == (1.0, 0.5, True)
    assert ev.score_item(sources, expected, k=2) == (0.5, 0.5, True)
    assert ev.score_item(sources, expected, k=1) == (0.0, 0.0, False)


def test_contains_and_path_normalisation():
    exp = [{"relative_path": "./docs\\a.md", "contains": "Refresh Token"}]
    assert ev.score_item([src("docs/a.md", "the refresh token flow")], exp, 5) == (1.0, 1.0, True)
    assert ev.score_item([src("docs/a.md", "other part")], exp, 5) == (0.0, 0.0, False)


def test_graph_sources_are_ignored():
    exp = [{"relative_path": "a.md"}]
    sources = [src("a.md", score_type="graph"), src("z.md"), src("a.md")]
    assert ev.score_item(sources, exp, 2) == (1.0, 0.5, True)


def test_summarise_per_project_and_overall():
    results = [
        ev.ItemResult("crm", 1.0, 1.0, True),
        ev.ItemResult("crm", 0.5, 0.5, True),
        ev.ItemResult("hr", 0.0, 0.0, False),
        ev.ItemResult("hr", 1.0, 1 / 3, True),
    ]
    s = ev.summarise(results)
    assert s.count == 4
    assert s.recall == pytest.approx(2.5 / 4)
    assert s.mrr == pytest.approx((1 + 0.5 + 0 + 1 / 3) / 4)
    assert s.hit_rate == pytest.approx(0.75)
    assert s.per_project["crm"] == {"count": 2.0, "recall": 0.75, "mrr": 0.75, "hit_rate": 1.0}
    assert s.per_project["hr"]["hit_rate"] == 0.5
    assert ev.summarise([]).recall == 0.0


def test_load_golden_validates_and_skips_comments():
    lines = ["// comment", "", json.dumps({"question": "q", "project": "p", "expected": [{"relative_path": "a"}]})]
    items = ev.load_golden(lines)
    assert len(items) == 1 and items[0].line == 3 and items[0].module is None
    with pytest.raises(ValueError, match="dòng 1"):
        ev.load_golden(['{"question": "q", "expected": []}'])
    with pytest.raises(ValueError, match="JSON"):
        ev.load_golden(["{bad"])


def test_example_golden_file_is_valid():
    with open(ROOT / "eval" / "golden.example.jsonl", encoding="utf-8") as fh:
        assert len(ev.load_golden(fh)) >= 3


def _mock_client(monkeypatch, responder, seen):
    real = httpx.Client

    def factory(**kw):
        def handler(request):
            seen.append((request.headers.get("authorization"), json.loads(request.content)))
            return responder(json.loads(request.content))

        return real(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(httpx, "Client", factory)


def test_main_sends_token_and_exits_on_min_recall(monkeypatch, tmp_path, capsys):
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        json.dumps({"question": "q1", "project": "crm", "module": "auth", "expected": [{"relative_path": "a.md"}]}) + "\n"
        + json.dumps({"question": "q2", "project": "crm", "expected": [{"relative_path": "b.md"}]}) + "\n",
        encoding="utf-8",
    )
    seen = []
    _mock_client(monkeypatch, lambda body: httpx.Response(200, json={"context": "", "sources": [src("a.md")]}), seen)
    assert ev.main([str(golden), "--url", "http://rag", "--token", "tok", "--top-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "crm" in out and "TỔNG" in out and "0.500" in out
    assert seen[0] == ("Bearer tok", {"question": "q1", "top_k": 3, "project": "crm", "module": "auth"})
    assert ev.main([str(golden), "--url", "http://rag", "--min-recall", "0.9"]) == 1
    assert seen[-1][0] is None  # không token → không gửi header


def test_main_returns_2_on_http_error(monkeypatch, tmp_path):
    golden = tmp_path / "g.jsonl"
    golden.write_text(json.dumps({"question": "q", "expected": [{"relative_path": "a"}]}), encoding="utf-8")
    _mock_client(monkeypatch, lambda body: httpx.Response(401, json={"detail": "no"}), [])
    assert ev.main([str(golden), "--token", "bad"]) == 2
