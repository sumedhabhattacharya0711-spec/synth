"""Deterministic parts of hypothesis generation (no arXiv or LLM calls)."""

import pytest

from synth import orchestrator as orc


@pytest.mark.parametrize("raw, expected", [
    ("the attention mechanism for", "attention mechanism"),
    ('"diffusion models".', "diffusion models"),
])
def test_clean_term(raw, expected):
    assert orc.clean_term(raw) == expected


def test_tool_filter():
    assert orc.is_tool("Streamlit")
    assert orc.is_tool("github repository")
    assert not orc.is_tool("graph neural network")


def test_ps_presence_single_word_uses_word_boundaries():
    assert not orc._in_ps("art", "partial article retrieval")
    assert orc._in_ps("retrieval", "partial article retrieval")
    # Hyphens count as word boundaries, so "art" DOES match inside
    # "state-of-the-art" (the _in_ps docstring says otherwise).
    assert orc._in_ps("art", "state-of-the-art retrieval")


def test_ps_presence_multi_word_uses_substring():
    assert orc._in_ps("dense retrieval", "we need dense retrieval here")


def test_score_terms_is_deterministic_regardless_of_order():
    ps = "lightweight dense retrieval with a reranker for financial question answering"
    kp = [("dense retrieval", 0.9), ("question answering", 0.7)]
    terms = ["reranker", "dense retrieval", "question answering", "unrelated"]
    a = orc.score_terms(terms, ps, kp)
    assert a == orc.score_terms(list(reversed(terms)), ps, kp)
    assert a[0][0] == "dense retrieval"


def test_terms_compatible():
    assert orc._terms_compatible("dense retrieval", "question answering",
                                 "use dense retrieval for question answering.", set())
    far = "dense retrieval " + "x " * 400 + "question answering"
    assert not orc._terms_compatible("dense retrieval", "question answering", far, set())
    assert not orc._terms_compatible("dense retrieval", "quantum annealing", "dense retrieval only", {"dense"})


def _h(q, t="method"):
    return {"hypothesis": q, "search_queries": [q, q + " survey"], "section_type": t, "source_terms": [q]}


def test_deduplicate_drops_high_overlap():
    out = orc.deduplicate([_h("dense retrieval reranking"), _h("dense retrieval reranking methods"),
                           _h("speculative decoding")])
    assert [h["hypothesis"] for h in out] == ["dense retrieval reranking", "speculative decoding"]


def test_cap_per_section_type():
    out = orc.cap_raw_hypotheses([_h(f"topic {i}", "sota") for i in range(10)] + [_h("method a")],
                                 max_per_type=3)
    assert sum(h["section_type"] == "sota" for h in out) == 3
    assert len(out) == 4


def test_llm_output_validation():
    items = [
        {"hypothesis": "Use X for Y", "search_queries": ["x y", "", 3], "section_type": "SOTA"},
        {"hypothesis": "", "search_queries": ["q"]},
        {"hypothesis": "No queries", "search_queries": []},
        "not a dict",
        {"hypothesis": "Odd type", "search_queries": ["q"], "section_type": "other"},
    ]
    out = orc._validate_llm_hypotheses(items, top_n=5)
    assert out == [{"hypothesis": "Use X for Y", "search_queries": ["x y"], "section_type": "sota"},
                   {"hypothesis": "Odd type", "search_queries": ["q"], "section_type": "method"}]


def test_select_top_caps_each_category_at_three():
    hs = [{"hypothesis": f"h{i}", "search_queries": ["q"], "section_type": "sota",
           "source_terms": ["a"], "arxiv_hits": 5, "title_match_rate": 1.0} for i in range(6)]
    assert len(orc.select_top(hs, top_n=8)) == 3


def test_short_problem_statement_rejected():
    with pytest.raises(ValueError):
        orc.orchestrate_final("too short", llm=None)
