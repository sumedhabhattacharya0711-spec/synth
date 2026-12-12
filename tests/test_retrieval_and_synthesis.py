"""Chunking, grading, claim extraction and report cleanup (fake models by default)."""

from synth import agents, store, synthesis

MD = ("# Paper Title\n\n## Abstract\n\n" + "We study dense retrieval. " * 20 +
      "\n\n## Method\n\n" + "Our reranker reads query and passage jointly. " * 80 +
      "\n\n## References\n\n[1] Some reference that must be dropped.")


# ---------- chunking ----------

def test_split_by_headers_tracks_section_paths():
    paths = [p for p, _ in store.split_by_headers(MD)]
    assert "Paper Title > Abstract" in paths
    assert "Paper Title > References" in paths


def test_classify_section():
    assert store.classify_section("Paper > 3 Method") == "method"
    assert store.classify_section("Paper > Weird") == "body"


def test_chunks_skip_references_and_respect_token_limit():
    chunks = store.chunk_markdown(MD, {"doc_id": "abc", "title": "Paper Title"})
    assert chunks
    assert not any(c["metadata"]["section_type"] == "reference" for c in chunks)
    assert all(store.ntok(c["text"]) <= store.MAX_TOKENS for c in chunks)
    assert chunks[0]["id"] == "abc::chunk_0000"


# ---------- grading (thresholds are on the reranker's logit scale) ----------

def _grade(state, scores, question="dense retrieval reranking", text="unrelated words"):
    chunks = [{"rerank_score": s, "text": text, "title": "t", "section": "s"} for s in scores]
    return agents.grade_node(state(question=question, chunks=chunks))["grade"]


def test_no_chunks_is_irrelevant(state):
    assert agents.grade_node(state(question="q"))["grade"] == "irrelevant"


def test_strong_scores_are_sufficient(state):
    assert _grade(state, [5.0, 2.0, 1.0]) == "sufficient"


def test_very_low_top_score_is_irrelevant(state):
    assert _grade(state, [-3.0, -6.0]) == "irrelevant"


def test_middle_band_uses_keyword_overlap(state):
    assert _grade(state, [1.0, 0.2], text="dense retrieval with reranking") == "sufficient"
    assert _grade(state, [0.0, -0.2], text="dense retrieval only") == "insufficient"
    assert _grade(state, [0.0, -0.2], text="nothing in common") == "irrelevant"


# ---------- claims and report ----------

def test_extract_claims_cited_uncited_and_gap_sentences():
    answer = ("Hybrid search improves recall [1][3]. "
              "Rerankers trained on MS MARCO transfer well to financial question answering tasks "
              "in most of the settings that were evaluated by the authors. "
              "The passages do not cover latency on mobile hardware, which would need further research.")
    claims = synthesis.extract_claims(answer)
    assert claims[0] == {"text": "Hybrid search improves recall [1][3].", "cites": [1, 3]}
    assert len(claims) == 2
    assert claims[1]["cites"] == []


def test_verify_skips_refusals_without_llm(state):
    res = synthesis.verify_answer(state(answer="The indexed papers do not contain sufficient information."))
    assert res["verified"]
    assert "skipped" in res["trace"][-1]


def test_clean_report_removes_artifacts():
    assert synthesis.clean_report("A  claim [no citation].\n\n\n\nNext [no relevant passage]") == "A claim .\n\nNext"
