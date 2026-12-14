"""M4 — graph.py: schema index, chuẩn hóa thực thể, enrichment lọc theo project/module.

Driver Neo4j được thay bằng bản giả ghi lại (query, params); không cần Neo4j thật.
"""

import importlib
import sys

import pytest

pytest.importorskip("neo4j")


class _Session:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query, **params):
        self.log.append((" ".join(query.split()), params))
        return list(self.rows)


class _Driver:
    def __init__(self, rows=()):
        self.log = []
        self.rows = rows

    def session(self, database=None):
        return _Session(self.log, self.rows)


@pytest.fixture()
def graph(monkeypatch):
    monkeypatch.setenv("GRAPH_ENABLED", "true")
    monkeypatch.setenv("NEO4J_URI", "bolt://neo4j:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    sys.modules.pop("graph", None)
    module = importlib.import_module("graph")
    yield module
    sys.modules.pop("graph", None)


def test_schema_has_entity_composite_indexes_not_node_key(graph):
    driver = _Driver()
    graph._driver = driver
    graph.setup_schema()
    queries = [q for q, _ in driver.log]
    assert any("FOR (e:Entity) ON (e.key, e.project)" in q for q in queries)
    assert any("FOR (e:Entity) ON (e.name, e.project)" in q for q in queries)
    assert not any("NODE KEY" in q for q in queries)
    assert all("IF NOT EXISTS" in q for q in queries)


def test_save_entities_merges_on_normalised_key_and_project(graph):
    driver = _Driver()
    graph._driver = driver
    graph.save_entities("c1", [{"name": " JWT   Token ", "type": "Concept"}, {"name": "jwt token"},
                               {"name": "Billing"}, {"name": "  "}], "crm")
    merges = [p for q, p in driver.log if q.startswith("MERGE (e:Entity {key: $key, project: $project})")]
    assert [(p["key"], p["name"], p["project"]) for p in merges] == [
        ("jwt token", "JWT Token", "crm"), ("billing", "Billing", "crm"),
    ]
    co = [q for q, _ in driver.log if "CO_OCCURS_WITH" in q]
    assert len(co) == 1 and "e1.project = e2.project" in co[0]


def test_enrichment_filters_by_projects_and_module(graph):
    row = {"chunk_id": "x", "text": "t", "project": "crm", "module": "auth", "source_file": "a.md",
           "relative_path": "auth/a.md", "section": "auth/a.md", "matched_entities": ["JWT"]}
    driver = _Driver(rows=[row])
    graph._driver = driver
    out = graph.get_graph_enrichment(["a", "b"], limit=3, projects=["crm"], module="auth")
    assert out == [row]
    query, params = driver.log[0]
    assert params == {"ids": ["a", "b"], "lim": 3, "projects": ["crm"], "module": "auth"}
    assert "MATCH (e2:Entity {key: seed[0], project: seed[1]})" in query
    assert "($projects IS NULL OR c2.project IN $projects)" in query
    assert "($module IS NULL OR c2.module = $module)" in query


def test_enrichment_defaults_are_backward_compatible(graph):
    driver = _Driver()
    graph._driver = driver
    assert graph.get_graph_enrichment([]) == []
    assert driver.log == []
    graph.get_graph_enrichment(["a"])
    assert driver.log[0][1]["projects"] is None and driver.log[0][1]["module"] is None


def test_enrichment_errors_return_empty(graph):
    class _Broken:
        def session(self, database=None):
            raise RuntimeError("down")

    graph._driver = _Broken()
    assert graph.get_graph_enrichment(["a"], projects=["crm"]) == []


def test_project_graph_sets_module_and_relative_path_on_chunks(graph):
    from langchain_core.documents import Document

    driver = _Driver()
    graph._driver = driver
    chunk = Document(page_content="hello", metadata={
        "relative_path": "auth/a.md", "source_file": "a.md", "module": "auth", "section": "auth/a.md › H",
        "chunk_index": 0, "doc_type": "md", "file_type": "md",
    })
    assert graph.save_project_graph("crm", [(chunk, "pid-1")]) == 1
    joined = " ".join(q for q, _ in driver.log)
    assert "c.module" in joined and "c.relative_path" in joined and "c.section" in joined
    params = [p for _, p in driver.log if p]
    assert any("crm::auth/a.md" in str(p) for p in params)
