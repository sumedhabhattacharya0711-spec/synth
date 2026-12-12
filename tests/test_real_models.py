"""Checks that need the real BGE models. Skipped unless run with --real-models
(the first run downloads the models)."""

import pytest

pytestmark = pytest.mark.slow


def test_reranker_returns_raw_logits():
    """grade_node thresholds are on the logit scale; scores must not be squashed to 0-1."""
    from synth import retrieval

    scores = retrieval.reranker.predict([
        ("hybrid retrieval with BM25 and dense embeddings",
         "We combine BM25 with dense passage embeddings using reciprocal rank fusion."),
        ("hybrid retrieval with BM25 and dense embeddings",
         "The recipe calls for two cups of flour and a pinch of salt."),
    ])
    assert scores[0] > scores[1]
    assert float(scores[1]) < 0.0


def test_chunks_fit_the_real_tokenizer_limit():
    from synth import store

    md = "# T\n\n## Method\n\n" + "Cross-encoders score query-passage pairs jointly. " * 200
    chunks = store.chunk_markdown(md, {"doc_id": "x", "title": "T"})
    assert chunks
    assert all(store.ntok(c["text"]) <= store.MAX_TOKENS for c in chunks)


def test_query_and_matching_passage_are_close_in_embedding_space():
    import numpy as np
    from synth import store

    q = store.emb_model.encode(store.Q_PREFIX + "speculative decoding for faster LLM inference",
                               normalize_embeddings=True)
    good = store.emb_model.encode("Speculative decoding drafts tokens with a small model and verifies "
                                  "them with the large model to speed up inference.", normalize_embeddings=True)
    bad = store.emb_model.encode("Crop rotation improves soil nitrogen levels.", normalize_embeddings=True)
    assert float(np.dot(q, good)) > float(np.dot(q, bad))
