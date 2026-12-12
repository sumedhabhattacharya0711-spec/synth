"""End-to-end pipeline run with every external dependency faked.

Runs the same stage sequence as apps/streamlit_app.py:
structure PS -> orchestrator -> librarian -> MCP fallback check -> ingestion
-> BM25 rebuild -> synthesis + verification -> report.

The LLMs, arXiv, Semantic Scholar, PDF downloads and the MCP subprocess are
replaced, so it needs no network or API key. With --real-models it runs the
same flow on the real embedder and reranker.
"""

import time

import pytest
from fakes import PS_TEXT, FakeArxivResult, FakeLLM, fake_paper

from synth import agents, librarian, orchestrator, ps_parser, retrieval, store, synthesis


@pytest.fixture
def offline_pipeline(monkeypatch):
    llm = FakeLLM()
    for module, name in [(ps_parser, "fast"), (librarian, "fast"), (agents, "fast"),
                         (agents, "big"), (synthesis, "big")]:
        monkeypatch.setattr(module, name, llm)

    def arxiv_cached(query, max_results=5):
        return [FakeArxivResult(f"{query} for retrieval and question answering")
                for _ in range(max_results)], True

    def no_network(*args, **kwargs):
        raise AssertionError("the pipeline tried to download a PDF")

    mcp_calls = []
    monkeypatch.setattr(orchestrator, "arxiv_search_cached", arxiv_cached)
    monkeypatch.setattr(librarian, "arxiv_search",
                        lambda q, max_results=3: [fake_paper(q, i) for i in range(max_results)])
    monkeypatch.setattr(librarian, "s2_search", lambda q, limit=5: [])
    monkeypatch.setattr(librarian, "s2_get", lambda *a, **k: None)
    monkeypatch.setattr(synthesis, "s2_get", lambda *a, **k: None)
    monkeypatch.setattr(synthesis.urllib.request, "urlretrieve", no_network)
    monkeypatch.setattr(agents, "run_mcp_fallback", lambda *a, **k: mcp_calls.append(a) or [])
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return llm, mcp_calls


def test_full_pipeline_produces_verified_cited_report(offline_pipeline):
    llm, mcp_calls = offline_pipeline
    chunks_before = store.collection.count()

    # Stage 1: structure the pasted problem statement
    ps_data = ps_parser.structure_ps_text(PS_TEXT, source="text")
    PS = ps_data["clean_text"]
    assert len(PS) >= 100

    # Stage 2: hypotheses
    domain_anchor = orchestrator.extract_domain_anchor(PS)
    hypotheses = orchestrator.orchestrate_final(PS, llm, top_n=5, weights=ps_data["weights"] or None,
                                                deliverables=ps_data["deliverables"] or None)
    assert hypotheses
    assert all(h["search_queries"] and h["section_type"] for h in hypotheses)

    # Stage 3: literature search (+ critic)
    papers = librarian.librarian_v2(hypotheses, ps=PS, depth=1, seeds_per_query=3,
                                    chase_top_n=5, max_total=60, domain_anchor=domain_anchor)
    assert papers
    assert all(p.get("source_hypothesis") for p in papers)

    # Stage 4: MCP fallback only for hypotheses with no papers
    for h in hypotheses:
        if not any(p.get("source_hypothesis", "")[:80] == h["hypothesis"][:80] for p in papers):
            papers.extend(agents.mcp_fallback_node(h, PS))

    # Stage 5: ingestion into the (throwaway) vector store
    added = synthesis.ingest_papers_quick(papers, max_papers=13)
    assert added > 0
    retrieval.rebuild_bm25()
    assert store.collection.count() == chunks_before + added

    # Stage 6: synthesis + claim verification
    report, sections = synthesis.synthesize(PS, hypotheses, papers)

    assert report.startswith("# Research Synthesis Report")
    assert len(sections) == len(hypotheses)
    for s in sections:
        assert s["answer"]
        assert s["citations"], "every section should cite retrieved passages"
        steps = " ".join(s["trace"])
        for stage in ("retrieve", "grade", "generate", "verify"):
            assert stage in steps
    assert any(s["verified"] for s in sections)
    for step in ("structure_ps", "hypotheses", "generate", "verify"):
        assert step in llm.calls
    assert len(mcp_calls) <= len(hypotheses)
